// Prints a version's section of CHANGELOG.md, used as its GitHub release notes.
//   node scripts/release-notes.mjs [version]   (default: the app's current version)
// Fails if the section is missing or empty, so no version ships without notes.
import { readFileSync } from "node:fs";

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");
const version = process.argv[2] ?? JSON.parse(read("src-tauri/tauri.conf.json")).version;
const sections = read("CHANGELOG.md").replace(/\r\n/g, "\n").split(/^## /m).slice(1);
const section = sections.find((s) => s.split(/\s/, 1)[0] === version);
const notes = section?.slice(section.indexOf("\n")).trim();
// Headings alone don't count as notes.
if (!notes || !/^(?!#)\S/m.test(notes)) {
  console.error(`::error::CHANGELOG.md has no notes for ${version}. Add a "## ${version} - YYYY-MM-DD" section.`);
  process.exit(1);
}
console.log(notes);
