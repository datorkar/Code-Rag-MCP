//! Text of the files in an index. Source code and plain text are read as they
//! are; documents (PDF, Word, PowerPoint, Excel, HTML) are converted to
//! Markdown, whose headings (`# Page 3`, `# Slide 4: Goals`) tell the chunker
//! and the search results where in the document a passage is.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use anyhow::{anyhow, bail, Context, Result};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

/// Text kept per document; the rest is dropped (huge data sheets).
const MAX_TEXT: usize = 8 * 1024 * 1024;
/// Largest unpacked XML part that is read (guards against zip bombs).
const MAX_PART: u64 = 256 * 1024 * 1024;
/// Documents are mostly images and fonts, so the size limit for source files
/// would skip many of them.
pub const MAX_DOCUMENT_BYTES: u64 = 200 * 1024 * 1024;
/// Spreadsheet rows per section; each section repeats the header row.
const ROWS_PER_SECTION: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Pdf,
    Word,
    Slides,
    Sheet,
    Html,
}

impl Kind {
    pub fn of(path: &str) -> Option<Kind> {
        Some(match extension(path).as_str() {
            "pdf" => Kind::Pdf,
            "docx" | "docm" => Kind::Word,
            "pptx" | "pptm" => Kind::Slides,
            "xlsx" | "xlsm" | "xlsb" | "xls" | "ods" => Kind::Sheet,
            "html" | "htm" | "xhtml" => Kind::Html,
            _ => return None,
        })
    }

    /// Sections (pages, slides, row ranges) are chunked one by one, so every
    /// result names exactly the page it is on.
    pub fn is_paged(self) -> bool {
        matches!(self, Kind::Pdf | Kind::Slides | Kind::Sheet)
    }
}

fn extension(path: &str) -> String {
    path.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default()
}

/// How a file is turned into indexed text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// As it is: source code, plain text.
    Source,
    /// As it is, with Markdown headings.
    Markdown,
    /// Converted to Markdown, so line numbers mean nothing to a reader.
    Document(Kind),
}

impl Format {
    /// `html_source`: HTML files are source code (see `IndexConfig::html_source`).
    pub fn of(path: &str, html_source: bool) -> Format {
        match Kind::of(path) {
            Some(Kind::Html) if html_source => Format::Source,
            Some(k) => Format::Document(k),
            None if matches!(extension(path).as_str(), "md" | "markdown" | "mdx") => Format::Markdown,
            None => Format::Source,
        }
    }

    pub fn is_document(self) -> bool {
        matches!(self, Format::Document(_))
    }

    /// Not handed to a separate process.
    pub fn in_process(self) -> bool {
        !matches!(self, Format::Document(k) if k != Kind::Html)
    }

    pub fn has_headings(self) -> bool {
        self != Format::Source
    }

    pub fn is_paged(self) -> bool {
        matches!(self, Format::Document(k) if k.is_paged())
    }
}

/// Text of a file, with what is missing from it (unreadable sheets or pages, cut off).
#[derive(Debug, Default)]
pub struct Text {
    pub text: String,
    pub warnings: Vec<String>,
}

/// Why a file has no text.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// In use by another program, no permission, ...: worth another try.
    #[error("cannot read the file: {0}")]
    Io(#[from] std::io::Error),
    /// Scanned, password protected, damaged or binary: stays that way until the file changes.
    #[error("no usable text: {0}")]
    NoText(String),
}

/// Read a file as the text that gets indexed. `cancel` stops a running conversion.
pub fn read_text(path: &Path, format: Format, cancel: Option<&AtomicBool>) -> Result<Text, ReadError> {
    if format.in_process() {
        return text_of(&std::fs::read(path)?, format);
    }
    crate::isolate::convert(path, cancel).unwrap_or_else(|| convert_file(path))
}

/// The indexed text of a file's bytes, for formats read [`Format::in_process`].
pub fn text_of(bytes: &[u8], format: Format) -> Result<Text, ReadError> {
    match format {
        Format::Document(kind) => convert_bytes(bytes, kind),
        _ => decode(bytes)
            .map(|text| Text { text, ..Default::default() })
            .ok_or_else(|| ReadError::NoText("binary file".into())),
    }
}

/// Convert a document in this process; the kind follows from the file name.
pub(crate) fn convert_file(path: &Path) -> Result<Text, ReadError> {
    let kind = Kind::of(&path.to_string_lossy()).ok_or_else(|| ReadError::NoText("not a document".into()))?;
    convert_bytes(&std::fs::read(path)?, kind)
}

fn convert_bytes(bytes: &[u8], kind: Kind) -> Result<Text, ReadError> {
    let mut warnings = Vec::new();
    // Nested content needs more stack than most threads have.
    let text = std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn_scoped(s, || match kind {
                Kind::Pdf => pdf(bytes, &mut warnings),
                Kind::Word => word(bytes),
                Kind::Slides => slides(bytes, &mut warnings),
                Kind::Sheet => sheet(bytes, &mut warnings),
                Kind::Html => html(bytes),
            })
            .map(|t| t.join().unwrap_or_else(|_| Err(anyhow!("the file could not be parsed"))))
    })?
    .map_err(|e| ReadError::NoText(format!("{e:#}")))?;
    let mut text = tidy(&text);
    if text.len() > MAX_TEXT {
        warnings.push(format!("only the first {} MB of text are indexed", MAX_TEXT >> 20));
        text.truncate(text.floor_char_boundary(MAX_TEXT));
    }
    if text.trim().is_empty() {
        let why = match warnings.first() {
            Some(w) => w.clone(),
            None => "no text found (scanned or images only?)".into(),
        };
        return Err(ReadError::NoText(why));
    }
    Ok(Text { text, warnings })
}

/// Bytes as text: UTF-8, UTF-16 with a byte order mark, else Windows-1252.
/// `None` for binary data.
pub fn decode(bytes: &[u8]) -> Option<String> {
    if let Some((enc, bom)) = encoding_rs::Encoding::for_bom(bytes) {
        // The mark stays part of UTF-8 text, as callers skip it themselves.
        let body = if enc == encoding_rs::UTF_8 { bytes } else { &bytes[bom..] };
        return Some(enc.decode_without_bom_handling(body).0.into_owned());
    }
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return None;
    }
    Some(match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        // Mostly valid UTF-8 with a damaged byte: keep the rest readable.
        Err(e) if e.valid_up_to() > 0 && bytes[..e.valid_up_to()].iter().any(|b| *b >= 0x80) => {
            String::from_utf8_lossy(bytes).into_owned()
        }
        Err(_) => encoding_rs::WINDOWS_1252.decode_without_bom_handling(bytes).0.into_owned(),
    })
}

/// Trailing spaces and runs of blank lines removed.
fn tidy(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank = 0;
    for line in s.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank += 1;
            continue;
        }
        if blank > 0 && !out.is_empty() {
            out.push('\n');
        }
        blank = 0;
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Body text whose lines must not turn into headings or open a code block
/// (which would hide the headings after it).
fn plain(text: &str) -> std::borrow::Cow<'_, str> {
    let special = |l: &str| ["#", "```", "~~~"].iter().any(|m| l.trim_start().starts_with(m));
    if !text.lines().any(special) {
        return text.into();
    }
    let lines: Vec<String> = text.lines().map(|l| if special(l) { format!("\\{l}") } else { l.into() }).collect();
    lines.join("\n").into()
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

// --- PDF ---------------------------------------------------------------------

fn pdf(bytes: &[u8], warnings: &mut Vec<String>) -> Result<String> {
    let mut doc = pdf_extract::Document::load_mem(bytes).context("damaged PDF")?;
    if doc.is_encrypted() {
        doc.decrypt("").map_err(|_| anyhow!("password protected"))?;
    }
    let mut out = String::new();
    let mut failed = 0;
    for page in doc.get_pages().into_keys() {
        // A page that can't be read must not cost the other pages.
        let text = catch_unwind(AssertUnwindSafe(|| {
            let mut s = String::new();
            let mut o = pdf_extract::PlainTextOutput::new(&mut s);
            pdf_extract::output_doc_page(&doc, &mut o, page).ok().map(|_| s)
        }));
        match text {
            Ok(Some(s)) => {
                let s = clean_page(&s);
                if !s.trim().is_empty() {
                    out.push_str(&format!("\n# Page {page}\n\n{s}"));
                }
            }
            _ => failed += 1,
        }
        if out.len() > MAX_TEXT {
            break;
        }
    }
    if failed > 0 {
        warnings.push(format!("{failed} page(s) could not be read"));
        if out.is_empty() {
            bail!("no page could be read");
        }
    }
    Ok(out)
}

/// Text of a page as someone would type it: ligatures spelled out, words that
/// were split at the end of a line joined. Empty when the font does not say
/// which characters it draws.
fn clean_page(s: &str) -> String {
    let unknown = |c: char| matches!(c, '\u{fffd}' | '\u{ffff}' | '\0');
    let bad = s.chars().filter(|c| unknown(*c)).count();
    if bad * 2 > s.chars().filter(|c| !c.is_whitespace()).count() {
        return String::new();
    }
    let mut out = String::with_capacity(s.len());
    for line in s.lines() {
        let line = line.trim();
        // "special-" + "ized for", but not "Vol-" + "2" or "X-" + "Ray".
        let split = out.ends_with("-\n")
            && out[..out.len() - 2].ends_with(char::is_lowercase)
            && line.starts_with(char::is_lowercase);
        if split {
            out.truncate(out.len() - 2);
        }
        for c in plain(line).chars().filter(|c| !unknown(*c)) {
            match c {
                '\u{fb00}' => out.push_str("ff"),
                '\u{fb01}' => out.push_str("fi"),
                '\u{fb02}' => out.push_str("fl"),
                '\u{fb03}' => out.push_str("ffi"),
                '\u{fb04}' => out.push_str("ffl"),
                '\u{ad}' => {}
                c => out.push(c),
            }
        }
        out.push('\n');
    }
    out
}

// --- Office Open XML -----------------------------------------------------------

type Zip<'a> = zip::ZipArchive<Cursor<&'a [u8]>>;

fn open_zip(bytes: &[u8]) -> Result<Zip<'_>> {
    // Password-protected Office files are OLE containers, not zips.
    if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]) {
        bail!("password protected or in an old Office format");
    }
    zip::ZipArchive::new(Cursor::new(bytes)).context("damaged Office file")
}

fn part(zip: &mut Zip, name: &str) -> Result<String> {
    let mut s = String::new();
    zip.by_name(name)?.take(MAX_PART).read_to_string(&mut s).with_context(|| format!("reading {name}"))?;
    Ok(s)
}

fn attr(e: &BytesStart, name: &str) -> Option<String> {
    let a = e.attributes().with_checks(false).flatten().find(|a| a.key.as_ref() == name)?;
    let raw = a.value.into_owned();
    Some(quick_xml::escape::unescape(&raw).map(|c| c.into_owned()).unwrap_or(raw))
}

/// Character or predefined entity reference (`amp`, `#233`).
fn entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let n = name.strip_prefix('#')?;
            char::from_u32(match n.strip_prefix('x') {
                Some(h) => u32::from_str_radix(h, 16).ok()?,
                None => n.parse().ok()?,
            })
        }
    }
}

/// `r:id -> target` of a `.rels` part.
fn relations(xml: &str) -> HashMap<String, (String, String)> {
    let mut out = HashMap::new();
    let mut r = Reader::from_str(xml);
    loop {
        match r.read_event() {
            Ok(Event::Empty(e) | Event::Start(e)) if e.local_name().as_ref() == "Relationship" => {
                if let (Some(id), Some(t)) = (attr(&e, "Id"), attr(&e, "Target")) {
                    out.insert(id, (attr(&e, "Type").unwrap_or_default(), t));
                }
            }
            Ok(Event::Eof) | Err(_) => return out,
            _ => {}
        }
    }
}

/// Name of the part a relation of `from` points to.
fn resolve(from: &str, target: &str) -> String {
    let mut path: Vec<&str> = match target.starts_with('/') {
        true => Vec::new(),
        false => from.rsplit_once('/').map_or(Vec::new(), |(dir, _)| dir.split('/').collect()),
    };
    for s in target.split('/') {
        match s {
            "" | "." => {}
            ".." => drop(path.pop()),
            s => path.push(s),
        }
    }
    path.join("/")
}

/// `(relation type, part name)` by id, for the relations of a part.
fn relations_of(zip: &mut Zip, name: &str) -> HashMap<String, (String, String)> {
    let (dir, file) = name.rsplit_once('/').unwrap_or(("", name));
    let rels = format!("{dir}{}_rels/{file}.rels", if dir.is_empty() { "" } else { "/" });
    let mut out = part(zip, &rels).map(|x| relations(&x)).unwrap_or_default();
    for (_, t) in out.values_mut() {
        *t = resolve(name, t);
    }
    out
}

fn by_type(rels: &HashMap<String, (String, String)>, ty: &str) -> Option<String> {
    rels.values().find(|(t, _)| t.rsplit('/').next() == Some(ty)).map(|(_, p)| p.clone())
}

/// The document itself. Its name is free: Word Online writes `word/document2.xml`.
fn main_part(zip: &mut Zip, usual: &str) -> String {
    by_type(&relations_of(zip, ""), "officeDocument").unwrap_or_else(|| usual.into())
}

/// Heading level per paragraph style. Style ids are translated in localized
/// Word versions ("Kop1"), the names in styles.xml are not.
fn heading_styles(xml: &str) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let mut r = Reader::from_str(xml);
    let mut id = None;
    loop {
        match r.read_event() {
            Ok(Event::Start(e) | Event::Empty(e)) => match e.local_name().as_ref() {
                "style" => id = attr(&e, "w:styleId"),
                "name" => {
                    let name = attr(&e, "w:val").unwrap_or_default().to_ascii_lowercase();
                    let level = match name.strip_prefix("heading ") {
                        // Below the document title.
                        Some(n) => n.parse::<usize>().ok().map(|n| n + 1),
                        None => (name == "title").then_some(1),
                    };
                    if let (Some(id), Some(l)) = (id.take(), level) {
                        out.insert(id, l);
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => return out,
            _ => {}
        }
    }
}

#[derive(Default)]
struct Para {
    text: String,
    level: Option<usize>,
    list: bool,
}

fn word(bytes: &[u8]) -> Result<String> {
    let mut zip = open_zip(bytes)?;
    let main = main_part(&mut zip, "word/document.xml");
    let rels = relations_of(&mut zip, &main);
    let other = |ty: &str| by_type(&rels, ty).unwrap_or_else(|| format!("word/{ty}.xml"));
    let styles = part(&mut zip, &other("styles")).map(|s| heading_styles(&s)).unwrap_or_default();
    let mut out = String::new();
    word_part(&part(&mut zip, &main)?, &styles, &mut out)?;
    for name in [other("footnotes"), other("endnotes")] {
        if let Ok(xml) = part(&mut zip, &name) {
            out.push('\n');
            word_part(&xml, &styles, &mut out)?;
        }
    }
    Ok(out)
}

fn word_part(xml: &str, styles: &HashMap<String, usize>, out: &mut String) -> Result<()> {
    let mut r = Reader::from_str(xml);
    // Text boxes nest paragraphs inside paragraphs.
    let mut paras: Vec<Para> = Vec::new();
    // Rows of the table being read; nested tables end up in the outer cell.
    let mut row: Vec<String> = Vec::new();
    let mut tables = 0;
    let mut in_text = false;
    // `mc:Fallback` repeats the content of `mc:Choice` for old versions.
    let mut skip = 0;
    loop {
        let ev = r.read_event().context("damaged document")?;
        let empty = matches!(ev, Event::Empty(_));
        match ev {
            Event::Eof => return Ok(()),
            Event::Start(e) | Event::Empty(e) => {
                let name = e.local_name();
                let name = name.as_ref();
                if skip > 0 || name == "Fallback" {
                    if !empty {
                        skip += 1;
                    }
                    continue;
                }
                match name {
                    "p" if !empty => paras.push(Para::default()),
                    "t" => in_text = !empty,
                    "tbl" if !empty => tables += 1,
                    "tr" if tables == 1 => row.clear(),
                    "tc" if tables == 1 => row.push(String::new()),
                    _ => {
                        let Some(p) = paras.last_mut() else { continue };
                        match name {
                            "tab" => p.text.push(' '),
                            "br" | "cr" => p.text.push('\n'),
                            "noBreakHyphen" => p.text.push('-'),
                            "numPr" => p.list = true,
                            "pStyle" => p.level = attr(&e, "w:val").and_then(|s| styles.get(&s).copied()),
                            _ => {}
                        }
                    }
                }
            }
            Event::End(_) if skip > 0 => skip -= 1,
            Event::Text(t) if in_text && skip == 0 => {
                if let Some(p) = paras.last_mut() {
                    p.text.push_str(&t);
                }
            }
            Event::GeneralRef(e) if in_text && skip == 0 => {
                if let (Some(p), Some(c)) = (paras.last_mut(), entity(&e)) {
                    p.text.push(c);
                }
            }
            Event::End(e) => match e.local_name().as_ref() {
                "t" => in_text = false,
                "p" => {
                    let Some(p) = paras.pop() else { continue };
                    let text = p.text.trim();
                    if text.is_empty() {
                        continue;
                    }
                    if tables > 0 {
                        if let Some(cell) = row.last_mut() {
                            if !cell.is_empty() {
                                cell.push(' ');
                            }
                            cell.push_str(&collapse(text));
                        }
                    } else if let Some(l) = p.level {
                        out.push_str(&format!("\n{} {}\n\n", "#".repeat(l.clamp(1, 6)), collapse(text)));
                    } else if p.list {
                        out.push_str(&format!("- {}\n", plain(text)));
                    } else {
                        out.push_str(&format!("{}\n\n", plain(text)));
                    }
                }
                "tr" if tables == 1 => {
                    if row.iter().any(|c| !c.is_empty()) {
                        out.push_str(&format!("| {} |\n", row.join(" | ")));
                    }
                }
                "tbl" => {
                    tables -= 1;
                    if tables == 0 {
                        row.clear();
                        out.push('\n');
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn slides(bytes: &[u8], warnings: &mut Vec<String>) -> Result<String> {
    let mut zip = open_zip(bytes)?;
    let main = main_part(&mut zip, "ppt/presentation.xml");
    let order = part(&mut zip, &main)?;
    let rels = relations_of(&mut zip, &main);
    // File numbers keep the order of creation; the presentation has the real order.
    let mut names = Vec::new();
    let mut r = Reader::from_str(&order);
    loop {
        match r.read_event().context("damaged presentation")? {
            Event::Empty(e) | Event::Start(e) if e.local_name().as_ref() == "sldId" => {
                names.push(attr(&e, "r:id").and_then(|id| rels.get(&id)).map(|(_, p)| p.clone()));
            }
            Event::Eof => break,
            _ => {}
        }
    }
    let mut out = String::new();
    let mut failed = 0;
    for (i, name) in names.iter().enumerate() {
        let slide = name.as_ref().and_then(|n| part(&mut zip, n).ok()).and_then(|xml| slide_text(&xml, false).ok());
        let (Some(name), Some((title, body))) = (name, slide) else {
            failed += 1;
            continue;
        };
        let notes = by_type(&relations_of(&mut zip, name), "notesSlide")
            .and_then(|n| part(&mut zip, &n).ok())
            .and_then(|xml| slide_text(&xml, true).ok())
            .map(|(_, text)| text)
            .unwrap_or_default();
        if title.is_empty() && body.is_empty() && notes.is_empty() {
            continue;
        }
        let title = if title.is_empty() { title } else { format!(": {title}") };
        out.push_str(&format!("\n# Slide {}{title}\n\n{body}", i + 1));
        if !notes.is_empty() {
            out.push_str(&format!("\nSpeaker notes:\n{notes}"));
        }
        if out.len() > MAX_TEXT {
            break;
        }
    }
    if failed > 0 {
        warnings.push(format!("{failed} slide(s) could not be read"));
    }
    Ok(out)
}

/// `(title, other text)` of a slide, or of the body of a notes page.
fn slide_text(xml: &str, notes: bool) -> Result<(String, String)> {
    let mut r = Reader::from_str(xml);
    let (mut title, mut body) = (String::new(), String::new());
    let mut para = String::new();
    // Placeholder type of the current shape (`None` = no placeholder).
    let mut ph: Option<String> = None;
    let mut in_text = false;
    let mut row: Option<Vec<String>> = None;
    loop {
        match r.read_event().context("damaged slide")? {
            Event::Eof => return Ok((title, body)),
            Event::Start(e) => match e.local_name().as_ref() {
                "sp" => ph = None,
                "ph" => ph = Some(attr(&e, "type").unwrap_or_default()),
                "p" => para.clear(),
                "t" => in_text = true,
                "br" => para.push(' '),
                "tr" => row = Some(Vec::new()),
                "tc" => {
                    if let Some(row) = &mut row {
                        row.push(String::new());
                    }
                }
                _ => {}
            },
            Event::Empty(e) => match e.local_name().as_ref() {
                "ph" => ph = Some(attr(&e, "type").unwrap_or_default()),
                "br" => para.push(' '),
                _ => {}
            },
            Event::Text(t) if in_text => para.push_str(&t),
            Event::GeneralRef(e) if in_text => para.extend(entity(&e)),
            Event::End(e) => match e.local_name().as_ref() {
                "t" => in_text = false,
                "sp" => ph = None,
                "p" => {
                    let text = collapse(&para);
                    para.clear();
                    let kind = ph.as_deref();
                    if text.is_empty() || matches!(kind, Some("sldNum" | "dt" | "ftr" | "hdr")) {
                        continue;
                    }
                    if notes && kind != Some("body") {
                        continue;
                    }
                    if let Some(cell) = row.as_mut().and_then(|r| r.last_mut()) {
                        if !cell.is_empty() {
                            cell.push(' ');
                        }
                        cell.push_str(&text);
                    } else if matches!(kind, Some("title" | "ctrTitle")) {
                        if !title.is_empty() {
                            title.push(' ');
                        }
                        title.push_str(&text);
                    } else {
                        body.push_str(&format!("{}\n", plain(&text)));
                    }
                }
                "tr" => {
                    if let Some(row) = row.take().filter(|r| r.iter().any(|c| !c.is_empty())) {
                        body.push_str(&format!("| {} |\n", row.join(" | ")));
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

// --- spreadsheets ----------------------------------------------------------------

fn sheet(bytes: &[u8], warnings: &mut Vec<String>) -> Result<String> {
    use calamine::{Data, Error, Reader as _, Sheets, XlsxError};
    let mut book = calamine::open_workbook_auto_from_rs(Cursor::new(bytes))
        .map_err(|e| anyhow!("damaged or password protected ({e})"))?;
    let mut out = String::new();
    for name in book.sheet_names() {
        let mut rows = Rows::default();
        let read: Result<(), Error> = if let Sheets::Xlsx(x) = &mut book {
            // Cell by cell: one stray cell in the last row would otherwise
            // allocate the whole grid in between.
            (|| {
                let mut cells = x.worksheet_cells_reader(&name)?;
                while let Some(c) = cells.next_cell()? {
                    if !rows.push(c.get_position(), &Data::from(c.get_value().clone())) {
                        break;
                    }
                }
                Ok(())
            })()
            .map_err(Error::Xlsx)
        } else {
            book.worksheet_range(&name).map(|range| {
                let (r0, c0) = range.start().unwrap_or_default();
                for (r, c, v) in range.used_cells() {
                    if !rows.push((r0 + r as u32, c0 + c as u32), v) {
                        break;
                    }
                }
            })
        };
        match read {
            // Charts have no cells.
            Err(Error::Xlsx(XlsxError::NotAWorksheet(_))) => continue,
            // What was read until then is still useful.
            Err(e) => warnings.push(format!("sheet '{name}' could not be read completely ({e})")),
            Ok(()) => {}
        }
        let rows = rows.lines();
        let Some((_, header)) = rows.first() else { continue };
        for (n, part) in rows.chunks(ROWS_PER_SECTION).enumerate() {
            let (a, b) = (part[0].0, part[part.len() - 1].0);
            out.push_str(&format!("\n# Sheet {}, rows {a}-{b}\n\n", collapse(&name)));
            if n > 0 {
                out.push_str(header);
                out.push('\n');
            }
            for (_, line) in part {
                out.push_str(line);
                out.push('\n');
            }
            if out.len() > MAX_TEXT {
                return Ok(out);
            }
        }
    }
    Ok(out)
}

/// Cells with content, row by row.
#[derive(Default)]
struct Rows {
    rows: Vec<(u32, Vec<(u32, String)>)>,
    bytes: usize,
}

impl Rows {
    /// Returns false when there is more than enough text.
    fn push(&mut self, (row, col): (u32, u32), v: &calamine::Data) -> bool {
        let text = cell_text(v);
        if !text.is_empty() {
            self.bytes += text.len() + 3;
            match self.rows.last_mut() {
                Some((r, cells)) if *r == row => cells.push((col, text)),
                _ => self.rows.push((row, vec![(col, text)])),
            }
        }
        self.bytes <= MAX_TEXT
    }

    /// `(row number, "| a | b |")`; columns before the first used one are left out.
    fn lines(self) -> Vec<(usize, String)> {
        let first = self.rows.iter().flat_map(|r| &r.1).map(|c| c.0).min().unwrap_or(0);
        self.rows
            .into_iter()
            .map(|(row, cells)| {
                let mut line = String::from("|");
                let mut next = first;
                for (col, text) in cells {
                    // Empty cells keep the columns aligned, except for far-off cells.
                    for _ in 0..col.saturating_sub(next).min(50) {
                        line.push_str("  |");
                    }
                    line.push_str(&format!(" {text} |"));
                    next = col + 1;
                }
                (row as usize + 1, line)
            })
            .collect()
    }
}

fn cell_text(c: &calamine::Data) -> String {
    use calamine::Data;
    match c {
        Data::Empty | Data::Error(_) => String::new(),
        Data::DateTime(d) if d.is_datetime() => d.as_datetime().map_or_else(
            || c.to_string(),
            |t| t.format("%Y-%m-%d %H:%M").to_string().trim_end_matches(" 00:00").to_string(),
        ),
        // 0.6000000000000001 -> 0.6; Excel itself keeps 15 digits.
        Data::Float(f) => format!("{f:.14e}").parse::<f64>().unwrap_or(*f).to_string(),
        c => collapse(&c.to_string()),
    }
}

// --- HTML --------------------------------------------------------------------------

fn html(bytes: &[u8]) -> Result<String> {
    use htmd::element_handler::{HandlerResult, Handlers};
    use htmd::options::{Options, TranslationMode};
    static CHARSET: &[u8] = b"charset=";
    // UTF-8 unless the page says otherwise.
    let head = &bytes[..bytes.len().min(2048)];
    let declared = head
        .windows(CHARSET.len())
        .position(|w| w.eq_ignore_ascii_case(CHARSET))
        .map(|p| &head[p + CHARSET.len()..])
        .map(|r| r.strip_prefix(b"\"").or(r.strip_prefix(b"'")).unwrap_or(r))
        .and_then(|r| encoding_rs::Encoding::for_label(r.split(|b| b"\"'>; /".contains(b)).next()?));
    let src = match declared {
        Some(enc) if std::str::from_utf8(bytes).is_err() => enc.decode(bytes).0.into_owned(),
        _ => decode(bytes).ok_or_else(|| anyhow!("binary file"))?,
    };
    let conv = htmd::HtmlToMarkdown::builder()
        .options(Options {
            ul_bullet_spacing: 1,
            ol_number_spacing: 1,
            pad_table_cells: false,
            // Deep nesting would overflow the stack.
            nesting_depth_limit: htmd::options::NestingDepthLimit::Omit(200),
            translation_mode: TranslationMode::Pure,
            ..Default::default()
        })
        .skip_tags(vec![
            "head", "script", "style", "noscript", "template", "nav", "footer", "aside", "svg", "img", "iframe", "button",
            "select", "textarea",
        ])
        // Addresses only dilute the text.
        .add_handler(vec!["a", "strong", "b", "em", "i", "span"], |h: &dyn Handlers, e: &htmd::Element| {
            Some(HandlerResult::from(h.walk_children(e.node, e.context).content))
        })
        .build();
    Ok(unescape_markdown(&conv.convert(src.trim_start_matches('\u{feff}'))?))
}

/// `my\_name` -> `my_name`: the text is searched, not rendered. Code is left
/// as it is.
fn unescape_markdown(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    // Marker that closes the current code block.
    let mut fence: Option<&str> = None;
    let run = |s: &str| s.len() - s.trim_start_matches('`').len();
    for line in s.split_inclusive('\n') {
        let start = line.trim_start_matches([' ', '>']).trim_end();
        if let Some(f) = fence {
            if start == f {
                fence = None;
            }
            out.push_str(line);
            continue;
        }
        if run(start) >= 3 {
            fence = Some(&start[..run(start)]);
            out.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(i) = rest.find(['\\', '`']) {
            out.push_str(&rest[..i]);
            rest = &rest[i..];
            let n = run(rest);
            if n > 0 {
                // `code`: up to the next run of the same length.
                let ticks = &rest[..n];
                let mut end = n;
                while let Some(j) = rest[end..].find('`') {
                    end += j;
                    let m = run(&rest[end..]);
                    end += m;
                    if m == n {
                        break;
                    }
                }
                let closed = end > n && rest[..end].ends_with(ticks);
                let end = if closed { end } else { n };
                out.push_str(&rest[..end]);
                rest = &rest[end..];
            } else {
                rest = &rest[1..];
                match rest.chars().next() {
                    Some(c) if c.is_ascii_punctuation() => {
                        out.push(c);
                        rest = &rest[1..];
                    }
                    _ => out.push('\\'),
                }
            }
        }
        out.push_str(rest);
    }
    out
}

// --- cache ---------------------------------------------------------------------------

/// Lines of a file as they were indexed. Converted documents are kept in
/// memory: a search looks at the files of all its results.
pub fn read_lines(path: &Path, format: Format) -> Option<Arc<Vec<String>>> {
    let load = || {
        let text = read_text(path, format, None).ok()?.text;
        Some(Arc::new(text.lines().map(str::to_string).collect::<Vec<_>>()))
    };
    if !format.is_document() {
        return load();
    }
    const MAX_CACHED: usize = 64 * 1024 * 1024;
    type Entry = (SystemTime, u64, Arc<Vec<String>>, usize);
    static CACHE: OnceLock<Mutex<HashMap<std::path::PathBuf, Entry>>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    let (mtime, size) = (meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), meta.len());
    let cache = CACHE.get_or_init(Default::default);
    if let Some((t, s, lines, _)) = cache.lock().unwrap().get(path) {
        if (*t, *s) == (mtime, size) {
            return Some(lines.clone());
        }
    }
    let lines = load()?;
    let bytes: usize = lines.iter().map(|l| l.len() + 24).sum();
    let mut c = cache.lock().unwrap();
    if c.values().map(|e| e.3).sum::<usize>() + bytes > MAX_CACHED {
        c.clear();
    }
    c.insert(path.to_path_buf(), (mtime, size, lines.clone(), bytes));
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zipped(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, text) in parts {
            z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(text.as_bytes()).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    fn read(name: &str, bytes: &[u8]) -> Result<String, ReadError> {
        read_full(name, bytes).map(|t| t.text)
    }

    fn read_full(name: &str, bytes: &[u8]) -> Result<Text, ReadError> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        read_text(&p, Format::of(name, false), None)
    }

    #[test]
    fn word_headings_lists_tables() {
        let styles = r#"<w:styles xmlns:w="w"><w:style w:type="paragraph" w:styleId="Kop1"><w:name w:val="heading 1"/></w:style></w:styles>"#;
        let doc = r##"<w:document xmlns:w="w" xmlns:mc="mc"><w:body>
<w:p><w:pPr><w:pStyle w:val="Kop1"/></w:pPr><w:r><w:t>Schade</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">Armor &amp; shields </w:t></w:r><w:r><w:t>g&#233;nial</w:t></w:r><w:del><w:r><w:delText>old</w:delText></w:r></w:del></w:p>
<w:p><w:r><w:t>#not a heading</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>first</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Type</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
<w:p><w:r><mc:AlternateContent><mc:Choice><w:txbxContent><w:p><w:r><w:t>Box</w:t></w:r></w:p></w:txbxContent></mc:Choice><mc:Fallback><w:p><w:r><w:t>Box again</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent></w:r></w:p>
</w:body></w:document>"##;
        let t = read("a.docx", &zipped(&[("word/document.xml", doc), ("word/styles.xml", styles)])).unwrap();
        assert_eq!(t, "## Schade\n\nArmor & shields génial\n\n\\#not a heading\n\n- first\n| Type | Value |\n\nBox\n");
    }

    #[test]
    fn slides_in_presentation_order_with_notes() {
        let rel = |id: &str, ty: &str, t: &str| format!(r#"<Relationships><Relationship Id="{id}" Type="x/{ty}" Target="{t}"/></Relationships>"#);
        let slide = |title: &str, text: &str| {
            format!(r#"<p:sld><p:sp><p:nvPr><p:ph type="title"/></p:nvPr><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:sp><p:sp><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sp></p:sld>"#)
        };
        let t = read("a.pptx", &zipped(&[
            ("ppt/presentation.xml", r#"<p><p:sldIdLst><p:sldId id="1" r:id="b"/><p:sldId id="2" r:id="a"/></p:sldIdLst></p>"#),
            ("ppt/_rels/presentation.xml.rels", r#"<R><Relationship Id="a" Type="x/slide" Target="slides/slide1.xml"/><Relationship Id="b" Type="x/slide" Target="slides/slide2.xml"/></R>"#),
            ("ppt/slides/slide1.xml", &slide("Budget", "Money")),
            ("ppt/slides/slide2.xml", &slide("Goals", "Ship it")),
            ("ppt/slides/_rels/slide2.xml.rels", &rel("n", "notesSlide", "../notesSlides/notesSlide1.xml")),
            ("ppt/notesSlides/notesSlide1.xml", r#"<p:notes><p:sp><p:ph type="body" idx="1"/><a:p><a:t>Smile</a:t></a:p></p:sp><p:sp><p:ph type="sldNum"/><a:p><a:t>1</a:t></a:p></p:sp></p:notes>"#),
        ])).unwrap();
        assert_eq!(t, "# Slide 1: Goals\n\nShip it\n\nSpeaker notes:\nSmile\n\n# Slide 2: Budget\n\nMoney\n");
    }

    #[test]
    fn sheet_sections_repeat_the_header() {
        let mut rows = String::from(r#"<row r="1"><c r="A1" t="inlineStr"><is><t>Weapon</t></is></c><c r="B1" t="inlineStr"><is><t>Damage</t></is></c></row>"#);
        for i in 2..=50 {
            rows += &format!(r#"<row r="{i}"><c r="A{i}" t="inlineStr"><is><t>Sword {i}</t></is></c><c r="B{i}"><v>{i}</v></c></row>"#);
        }
        let ns = r#"xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships""#;
        let t = read("a.xlsx", &zipped(&[
            ("_rels/.rels", r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#),
            ("xl/workbook.xml", &format!(r#"<workbook {ns}><sheets><sheet name="Items" sheetId="1" r:id="r1"/></sheets></workbook>"#)),
            ("xl/_rels/workbook.xml.rels", r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#),
            ("xl/worksheets/sheet1.xml", &format!("<worksheet {ns}><sheetData>{rows}</sheetData></worksheet>")),
        ])).unwrap();
        assert!(t.starts_with("# Sheet Items, rows 1-40\n\n| Weapon | Damage |\n| Sword 2 | 2 |\n"), "{t}");
        assert!(t.contains("# Sheet Items, rows 41-50\n\n| Weapon | Damage |\n| Sword 41 | 41 |\n"), "{t}");
    }

    #[test]
    fn pdf_page_cleanup() {
        assert_eq!(clean_page("more dif\u{fb01}cult to com-\npile, X-\nRay\n#1"), "more difficult to compile, X-\nRay\n\\#1\n");
        assert_eq!(clean_page("\u{ffff}\u{ffff} a"), "");
    }

    #[test]
    fn html_without_navigation() {
        let page = "<html><head><title>x</title><style>p{}</style></head><body><nav>Home | About</nav><h2>Build steps</h2><p>Run <b>build_all</b> from <a href='http://long'>the wiki</a>.</p><script>var x;</script></body></html>";
        assert_eq!(read("a.html", page.as_bytes()).unwrap(), "## Build steps\n\nRun build_all from the wiki.\n");
        let latin = b"<html><meta charset=\"iso-8859-1\"><body><p>caf\xe9</p></body></html>";
        assert_eq!(read("b.htm", latin).unwrap(), "café\n");
    }

    #[test]
    fn encodings_and_unusable_files() {
        assert_eq!(decode(b"\xff\xfeh\x00i\x00").unwrap(), "hi");
        assert_eq!(decode(b"caf\xe9").unwrap(), "café");
        assert_eq!(decode("é ok".as_bytes()).unwrap(), "é ok");
        assert!(matches!(read("a.doc", b"\xd0\xcf\x00\x00"), Err(ReadError::NoText(_))));
        assert!(matches!(read("a.docx", b"\xd0\xcf\x11\xe0\x00"), Err(ReadError::NoText(_))));
        assert!(matches!(read("a.pdf", b"%PDF-1.4 broken"), Err(ReadError::NoText(_))));
        assert!(matches!(read_text(Path::new("/nonexistent.pdf"), Format::Document(Kind::Pdf), None), Err(ReadError::Io(_))));
    }

    #[test]
    fn word_main_part_may_have_any_name() {
        let doc = r##"<w:document><w:body><w:p><w:pPr><w:pStyle w:val="K"/></w:pPr><w:r><w:t>Title</w:t></w:r></w:p>
<w:p><w:r><w:t>one</w:t><w:br/><w:t># two</w:t><w:br/><w:t>```</w:t></w:r></w:p></w:body></w:document>"##;
        let t = read("a.docx", &zipped(&[
            ("_rels/.rels", r#"<R><Relationship Id="r" Type="http://x/officeDocument" Target="/word/document2.xml"/></R>"#),
            ("word/_rels/document2.xml.rels", r#"<R><Relationship Id="s" Type="http://x/styles" Target="styles2.xml"/></R>"#),
            ("word/document2.xml", doc),
            ("word/styles2.xml", r#"<s><w:style w:styleId="K"><w:name w:val="heading 1"/></w:style></s>"#),
        ])).unwrap();
        assert_eq!(t, "## Title\n\none\n\\# two\n\\```\n");
        assert_eq!(resolve("ppt/slides/slide1.xml", "../notesSlides/n.xml"), "ppt/notesSlides/n.xml");
    }

    #[test]
    fn slides_with_only_a_title_and_line_breaks() {
        let slide = |t: &str| format!(r#"<p:sld><p:sp><p:ph type="title"/><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sp></p:sld>"#);
        let pres = r#"<p><p:sldId r:id="a"/><p:sldId r:id="b"/><p:sldId r:id="gone"/></p>"#;
        let t = read_full("a.pptx", &zipped(&[
            ("ppt/presentation.xml", pres),
            ("ppt/_rels/presentation.xml.rels", r#"<R><Relationship Id="a" Type="x/slide" Target="slides/slide1.xml"/><Relationship Id="b" Type="x/slide" Target="slides/slide2.xml"/></R>"#),
            ("ppt/slides/slide1.xml", &slide("")),
            ("ppt/slides/slide2.xml", &slide(r#"Project</a:t></a:r><a:br><a:rPr lang="en"/></a:br><a:r><a:t>Kickoff"#)),
        ])).unwrap();
        assert_eq!(t.text, "# Slide 2: Project Kickoff\n");
        assert_eq!(t.warnings, ["1 slide(s) could not be read"]);
    }

    #[test]
    fn sheet_with_long_numbers_and_a_stray_cell() {
        let ns = r#"xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships""#;
        let rel = |id: &str, ty: &str, t: &str| format!(r#"<Relationship Id="{id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/{ty}" Target="{t}"/>"#);
        let rels = |s: String| format!(r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{s}</Relationships>"#);
        let cells = r#"<row r="2"><c r="B2"><v>4006381333931</v></c><c r="D2"><v>0.6000000000000001</v></c></row><row r="1048576"><c r="XFD1048576"><v>1</v></c></row>"#;
        let t = read_full("a.xlsx", &zipped(&[
            ("_rels/.rels", &rels(rel("r1", "officeDocument", "xl/workbook.xml"))),
            ("xl/workbook.xml", &format!(r#"<workbook {ns}><sheets><sheet name="W" sheetId="1" r:id="r1"/><sheet name="Bad" sheetId="2" r:id="r2"/></sheets></workbook>"#)),
            ("xl/_rels/workbook.xml.rels", &rels(rel("r1", "worksheet", "worksheets/sheet1.xml") + &rel("r2", "worksheet", "worksheets/sheet2.xml"))),
            ("xl/worksheets/sheet1.xml", &format!("<worksheet {ns}><sheetData>{cells}</sheetData></worksheet>")),
        ])).unwrap();
        assert!(t.text.starts_with("# Sheet W, rows 2-1048576\n\n| 4006381333931 |  | 0.6 |\n"), "{}", t.text);
        assert!(t.warnings.len() == 1 && t.warnings[0].contains("Bad"), "{:?}", t.warnings);
    }

    #[test]
    fn html_forms_and_backslashes() {
        let page = r"<body><form id='aspnetForm'><p>Path C:\Users\build and my_name</p><p>Use <code>a\.b</code> *now*</p><pre><code>\d+\.\d+
# x</code></pre><button>Go</button></form></body>";
        let t = read("a.html", page.as_bytes()).unwrap();
        assert_eq!(t, "Path C:\\Users\\build and my_name\n\nUse `a\\.b` *now*\n\n```\n\\d+\\.\\d+\n# x\n```\n");
        assert_eq!(Format::of("a.HTML", true), Format::Source);
        assert_eq!(unescape_markdown("a ``x`y\\_`` \\_ ` b\\*"), "a ``x`y\\_`` _ ` b*");
    }
}
