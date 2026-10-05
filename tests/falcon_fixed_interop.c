/*
 * Test-only subprocess harness for rust-keygen/tests/falcon_fixed_interop.rs.
 *
 * falcon_sign_dyn() hashes nonce || message, whereas FN-DSA hashes
 * nonce || ph_flag || context_len || context || message.  The "fips"
 * operations below deliberately use the streamed API to inject the empty
 * FN-DSA domain header (00 00) between the nonce and this message.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "falcon.h"

#define INTEROP_TMP_SIZE                                                     \
	(FALCON_TMPSIZE_SIGNDYN(10) > FALCON_TMPSIZE_KEYGEN(10)                  \
		? FALCON_TMPSIZE_SIGNDYN(10) : FALCON_TMPSIZE_KEYGEN(10))

static const unsigned char message[] = "rust-keygen C differential message v1";
static const unsigned char fips_empty_domain[] = { 0x00, 0x00 };

static void
write_hex(const char *label, const unsigned char *value, size_t length)
{
	size_t u;

	printf("%s ", label);
	for (u = 0; u < length; u ++) {
		printf("%02x", value[u]);
	}
	putchar('\n');
}

static int
read_hex(unsigned char *value, size_t length, const char *text)
{
	size_t u;

	if (strlen(text) != 2 * length) {
		return 0;
	}
	for (u = 0; u < length; u ++) {
		unsigned x;

		if (sscanf(text + 2 * u, "%2x", &x) != 1) {
			return 0;
		}
		value[u] = (unsigned char)x;
	}
	return 1;
}

static int
parse_logn(const char *text, unsigned *logn)
{
	char *end;
	unsigned long value;

	value = strtoul(text, &end, 10);
	if (*text == '\0' || *end != '\0' || (value != 9 && value != 10)) {
		return 0;
	}
	*logn = (unsigned)value;
	return 1;
}

static int
verify_fips(const unsigned char *signature, size_t signature_length,
	const unsigned char *public_key, size_t public_key_length,
	unsigned char *temporary, size_t temporary_length)
{
	shake256_context hash_data;

	if (falcon_verify_start(&hash_data, signature, signature_length) != 0) {
		return 0;
	}
	shake256_inject(&hash_data, fips_empty_domain, sizeof fips_empty_domain);
	shake256_inject(&hash_data, message, sizeof message - 1);
	return falcon_verify_finish(signature, signature_length, FALCON_SIG_CT,
		public_key, public_key_length, &hash_data, temporary, temporary_length) == 0;
}

static int
generate(unsigned logn, const char *key_seed_text, const char *sign_seed_text)
{
	unsigned char key_seed[48];
	unsigned char sign_seed[48];
	unsigned char private_key[FALCON_PRIVKEY_SIZE(10)];
	unsigned char public_key[FALCON_PUBKEY_SIZE(10)];
	unsigned char fips_signature[FALCON_SIG_CT_SIZE(10)];
	unsigned char legacy_signature[FALCON_SIG_CT_SIZE(10)];
	unsigned char nonce[40];
	unsigned char temporary[INTEROP_TMP_SIZE];
	shake256_context rng;
	shake256_context hash_data;
	size_t private_key_length;
	size_t public_key_length;
	size_t fips_signature_length;
	size_t legacy_signature_length;
	unsigned attempt;
	int result;

	if (!read_hex(key_seed, sizeof key_seed, key_seed_text)
		|| !read_hex(sign_seed, sizeof sign_seed, sign_seed_text))
	{
		fprintf(stderr, "invalid 48-byte seed\n");
		return 1;
	}

	private_key_length = FALCON_PRIVKEY_SIZE(logn);
	public_key_length = FALCON_PUBKEY_SIZE(logn);
	shake256_init_prng_from_seed(&rng, key_seed, sizeof key_seed);
	result = FALCON_ERR_INTERNAL;
	for (attempt = 0; attempt < 128; attempt ++) {
		/*
		 * falcon_ntrugen_keygen() can reject a candidate internally but
		 * has a void return type. Retry the API call with its continuously
		 * consumed SHAKE stream, just as a key generator must do on an
		 * invalid candidate.
		 */
		memset(private_key, 0, private_key_length);
		memset(public_key, 0, public_key_length);
		result = falcon_keygen_make(&rng, logn, private_key, private_key_length,
			public_key, public_key_length, temporary, sizeof temporary);
		if (result == 0) {
			break;
		}
	}
	if (result != 0) {
		fprintf(stderr, "falcon_keygen_make failed after %u attempts: %d\n",
			attempt, result);
		return 1;
	}

	/*
	 * This is intentionally not falcon_sign_dyn(): that legacy wrapper
	 * omits the two-byte empty FN-DSA domain header.
	 */
	shake256_init_prng_from_seed(&rng, sign_seed, sizeof sign_seed);
	if (falcon_sign_start(&rng, nonce, &hash_data) != 0) {
		fprintf(stderr, "falcon_sign_start failed\n");
		return 1;
	}
	shake256_inject(&hash_data, fips_empty_domain, sizeof fips_empty_domain);
	shake256_inject(&hash_data, message, sizeof message - 1);
	fips_signature_length = FALCON_SIG_CT_SIZE(logn);
	if (falcon_sign_dyn_finish(&rng, fips_signature, &fips_signature_length,
		FALCON_SIG_CT, private_key, private_key_length, &hash_data, nonce,
		temporary, sizeof temporary) != 0
		|| !verify_fips(fips_signature, fips_signature_length,
			public_key, public_key_length, temporary, sizeof temporary))
	{
		fprintf(stderr, "FN-DSA-domain C signature failed to verify\n");
		return 1;
	}

	/*
	 * Emit a genuine legacy signature as a negative domain-separation
	 * control. Rust must reject it under DomainSeparation::None.
	 */
	shake256_init_prng_from_seed(&rng, sign_seed, sizeof sign_seed);
	legacy_signature_length = FALCON_SIG_CT_SIZE(logn);
	if (falcon_sign_dyn(&rng, legacy_signature, &legacy_signature_length,
		FALCON_SIG_CT, private_key, private_key_length,
		message, sizeof message - 1, temporary, sizeof temporary) != 0
		|| falcon_verify(legacy_signature, legacy_signature_length, FALCON_SIG_CT,
			public_key, public_key_length, message, sizeof message - 1,
			temporary, sizeof temporary) != 0)
	{
		fprintf(stderr, "legacy C signature failed to verify\n");
		return 1;
	}

	write_hex("PRIVATE", private_key, private_key_length);
	write_hex("PUBLIC", public_key, public_key_length);
	write_hex("FIPS_SIGNATURE", fips_signature, fips_signature_length);
	write_hex("LEGACY_SIGNATURE", legacy_signature, legacy_signature_length);
	return 0;
}

static int
verify(const char *domain, const char *public_key_text, const char *signature_text)
{
	unsigned char public_key[FALCON_PUBKEY_SIZE(10)];
	unsigned char signature[FALCON_SIG_CT_SIZE(10)];
	unsigned char temporary[FALCON_TMPSIZE_VERIFY(10)];
	unsigned header;
	unsigned logn;
	size_t public_key_length;
	size_t signature_length;
	int result;

	if (strlen(public_key_text) < 2
		|| sscanf(public_key_text, "%2x", &header) != 1
		|| (header & 0xF0) != 0)
	{
		fprintf(stderr, "invalid public key encoding\n");
		return 1;
	}
	logn = header & 0x0F;
	if (logn != 9 && logn != 10) {
		fprintf(stderr, "unsupported public key logn\n");
		return 1;
	}
	public_key_length = FALCON_PUBKEY_SIZE(logn);
	signature_length = FALCON_SIG_CT_SIZE(logn);
	if (!read_hex(public_key, public_key_length, public_key_text)
		|| !read_hex(signature, signature_length, signature_text))
	{
		fprintf(stderr, "invalid encoded key or signature\n");
		return 1;
	}

	if (strcmp(domain, "fips") == 0) {
		result = verify_fips(signature, signature_length, public_key,
			public_key_length, temporary, sizeof temporary) ? 0 : 1;
	} else if (strcmp(domain, "legacy") == 0) {
		result = falcon_verify(signature, signature_length, FALCON_SIG_CT,
			public_key, public_key_length, message, sizeof message - 1,
			temporary, sizeof temporary);
	} else {
		fprintf(stderr, "unknown domain\n");
		return 1;
	}
	if (result != 0) {
		fprintf(stderr, "%s signature failed to verify\n", domain);
		return 1;
	}
	puts("verified");
	return 0;
}

int
main(int argc, char *argv[])
{
	unsigned logn;

	if (argc == 5 && strcmp(argv[1], "generate") == 0
		&& parse_logn(argv[2], &logn))
	{
		return generate(logn, argv[3], argv[4]);
	}
	if (argc == 5 && strcmp(argv[1], "verify") == 0) {
		return verify(argv[2], argv[3], argv[4]);
	}
	fprintf(stderr,
		"usage: %s generate <9|10> <48-byte-key-seed-hex> <48-byte-sign-seed-hex>\n"
		"       %s verify <fips|legacy> <public-key-hex> <ct-signature-hex>\n",
		argv[0], argv[0]);
	return 1;
}
