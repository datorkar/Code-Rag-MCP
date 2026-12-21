// Verifies an updater signature the way the installed app does, so a release
// signed with the wrong key is never published.
//   UPDATER_PUBKEY=<base64 .pub> node scripts/verify-update.mjs <file> [<file>.sig]
// Format: minisign ("ED" = ed25519 over the BLAKE2b-512 hash of the file).
import { createHash, createPublicKey, verify } from "node:crypto";
import { readFileSync } from "node:fs";

const [file, sigFile = `${file}.sig`] = process.argv.slice(2);
const lines = (b64) => Buffer.from(b64.trim(), "base64").toString("utf8").split(/\r?\n/);
const fail = (m) => {
  console.error(`verify-update: ${m}`);
  process.exit(1);
};
if (!file || !process.env.UPDATER_PUBKEY) fail("usage: UPDATER_PUBKEY=... node scripts/verify-update.mjs <file>");

const pub = Buffer.from(lines(process.env.UPDATER_PUBKEY)[1] ?? "", "base64");
const [, sigLine = "", trusted = "", globalLine = ""] = lines(readFileSync(sigFile, "utf8"));
const sig = Buffer.from(sigLine, "base64");
if (pub.length !== 42 || sig.length !== 74) fail("malformed public key or signature");
if (sig.subarray(0, 2).toString() !== "ED") fail("unexpected signature algorithm");
if (!pub.subarray(2, 10).equals(sig.subarray(2, 10))) fail("signed with a different key than the app expects");

// Raw ed25519 key -> SPKI.
const key = createPublicKey({
  key: Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"), pub.subarray(10)]),
  format: "der",
  type: "spki",
});
const hash = createHash("blake2b512").update(readFileSync(file)).digest();
if (!verify(null, hash, key, sig.subarray(10))) fail("signature does not match the file");
const comment = Buffer.from(trusted.replace(/^trusted comment: /, ""));
if (!verify(null, Buffer.concat([sig.subarray(10), comment]), key, Buffer.from(globalLine, "base64"))) {
  fail("trusted comment was altered");
}
console.log(`verify-update: ${file} OK`);
