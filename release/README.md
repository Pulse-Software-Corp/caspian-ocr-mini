# Caspian OCR Mini · Release bundle verification

Use the verification key in the `v1.0.3` tag to check the CPU and CUDA packages, technical report, Overleaf source, terms, file inventories and evaluation data.

The 12 downloads are covered by a detached Ed25519 signature on the SHA-256 checksum list. The one-time key identifies this release only. Trust the pinned source revision before using its verification key. This signature alone cannot establish the publisher’s identity.

Public key fingerprint (SHA-256 of DER SubjectPublicKeyInfo)

`bf37a4559e1151fa4cd39102a981f521052650722ceb051e1d320d2065c604e2`

With OpenSSL 3, run these commands from the tagged source checkout. Place the 12 assets and the accompanying checksum file in a sibling directory named `downloads`.

```sh
openssl pkey -pubin -in release/public.pem -outform DER | openssl dgst -sha256
openssl pkeyutl -verify -pubin -inkey release/public.pem -rawin -in ../downloads/SHA256SUMS -sigfile release/SHA256SUMS.sig
cmp release/SHA256SUMS ../downloads/SHA256SUMS
(cd ../downloads && shasum -a 256 -c SHA256SUMS)
```

Check for a matching fingerprint, a successful signature check, identical checksum lists and 12 matching hashes before installation. For a single asset compare its `shasum -a 256` digest with the corresponding signed line. Model file hashes are listed separately in the signed `MANIFEST.json`. The signed `PROVENANCE_MANIFEST.json` records the digest of that inventory.
