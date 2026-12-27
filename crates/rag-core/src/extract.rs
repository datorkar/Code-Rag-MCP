//! Text of the files in an index. Source code and plain text are read as they
//! are; documents (PDF, Word, PowerPoint, Excel, HTML) are converted to
//! Markdown, whose headings (`# Page 3`, `# Slide 4: Goals`) tell the chunker
//! and the search results where in the document a passage is.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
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

/// The file is converted before indexing, so line numbers mean nothing to a reader.
pub fn is_document(path: &str) -> bool {
    Kind::of(path).is_some()
}

/// Uses Markdown headings: documents after conversion, and Markdown itself.
pub fn is_markdown(path: &str) -> bool {
    is_document(path) || matches!(extension(path).as_str(), "md" | "markdown" | "mdx")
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

/// Read a file as the text that gets indexed.
pub fn read_text(rel_path: &str, path: &Path) -> Result<String, ReadError> {
    let bytes = std::fs::read(path)?;
    let Some(kind) = Kind::of(rel_path) else {
        return decode(&bytes).ok_or_else(|| ReadError::NoText("binary file".into()));
    };
    // The parsers are third-party code fed with arbitrary files.
    let text = catch_unwind(AssertUnwindSafe(|| match kind {
        Kind::Pdf => pdf(&bytes),
        Kind::Word => word(&bytes),
        Kind::Slides => slides(&bytes),
        Kind::Sheet => sheet(&bytes),
        Kind::Html => html(&bytes),
    }))
    .unwrap_or_else(|_| Err(anyhow!("the file could not be parsed")))
    .map_err(|e| ReadError::NoText(format!("{e:#}")))?;
    let mut text = tidy(&text);
    if text.len() > MAX_TEXT {
        tracing::warn!("{rel_path}: only the first {} MB of text are indexed", MAX_TEXT >> 20);
        text.truncate(text.floor_char_boundary(MAX_TEXT));
    }
    if !text.lines().any(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        return Err(ReadError::NoText("no text found (scanned or images only?)".into()));
    }
    Ok(text)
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

/// A line of body text that must not turn into a heading.
fn plain(line: &str) -> std::borrow::Cow<'_, str> {
    if line.starts_with('#') { format!("\\{line}").into() } else { line.into() }
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

// --- PDF ---------------------------------------------------------------------

fn pdf(bytes: &[u8]) -> Result<String> {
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
        tracing::warn!("{failed} PDF page(s) could not be read");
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
    let styles = part(&mut zip, "word/styles.xml").map(|s| heading_styles(&s)).unwrap_or_default();
    let mut out = String::new();
    for name in ["word/document.xml", "word/footnotes.xml", "word/endnotes.xml"] {
        match part(&mut zip, name) {
            Ok(xml) => word_part(&xml, &styles, &mut out)?,
            Err(e) if name == "word/document.xml" => return Err(e),
            Err(_) => {}
        }
        out.push('\n');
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
                        out.push_str(&format!("- {text}\n"));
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

fn slides(bytes: &[u8]) -> Result<String> {
    let mut zip = open_zip(bytes)?;
    // File numbers keep the order of creation; the presentation has the real order.
    let order = part(&mut zip, "ppt/presentation.xml")?;
    let rels = relations(&part(&mut zip, "ppt/_rels/presentation.xml.rels")?);
    let mut names = Vec::new();
    let mut r = Reader::from_str(&order);
    loop {
        match r.read_event().context("damaged presentation")? {
            Event::Empty(e) | Event::Start(e) if e.local_name().as_ref() == "sldId" => {
                if let Some((_, t)) = attr(&e, "r:id").and_then(|id| rels.get(&id)) {
                    names.push(t.trim_start_matches("/ppt/").to_string());
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    let mut out = String::new();
    for (i, name) in names.iter().enumerate() {
        let Ok(xml) = part(&mut zip, &format!("ppt/{name}")) else { continue };
        let (title, body) = slide_text(&xml, false)?;
        let title = if title.is_empty() { String::new() } else { format!(": {title}") };
        out.push_str(&format!("\n# Slide {}{title}\n\n{body}", i + 1));
        let file = name.rsplit('/').next().unwrap_or(name);
        let notes = part(&mut zip, &format!("ppt/slides/_rels/{file}.rels"))
            .ok()
            .and_then(|r| relations(&r).into_values().find(|(ty, _)| ty.ends_with("/notesSlide")))
            .and_then(|(_, t)| part(&mut zip, &format!("ppt/{}", t.trim_start_matches("../").trim_start_matches("/ppt/"))).ok());
        if let Some(xml) = notes {
            let (_, text) = slide_text(&xml, true)?;
            if !text.is_empty() {
                out.push_str(&format!("\nSpeaker notes:\n{text}"));
            }
        }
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

fn sheet(bytes: &[u8]) -> Result<String> {
    use calamine::{Data, Reader as _};
    let mut book = calamine::open_workbook_auto_from_rs(Cursor::new(bytes))
        .map_err(|e| anyhow!("damaged or password protected ({e})"))?;
    let mut out = String::new();
    for name in book.sheet_names() {
        // Charts have no cells.
        let Ok(range) = book.worksheet_range(&name) else { continue };
        let first = range.start().map_or(0, |(r, _)| r as usize) + 1;
        let rows: Vec<(usize, String)> = range
            .rows()
            .enumerate()
            .filter_map(|(i, row)| {
                let cells: Vec<String> = row
                    .iter()
                    .map(|c| match c {
                        Data::Empty | Data::Error(_) => String::new(),
                        Data::DateTime(d) if d.is_datetime() => d.as_datetime().map_or_else(
                            || c.to_string(),
                            |t| t.format("%Y-%m-%d %H:%M").to_string().trim_end_matches(" 00:00").to_string(),
                        ),
                        // 0.6000000000000001 -> 0.6
                        Data::Float(f) => format!("{f:.11e}").parse::<f64>().unwrap_or(*f).to_string(),
                        c => collapse(&c.to_string()),
                    })
                    .collect();
                let used = cells.iter().rposition(|c| !c.is_empty())? + 1;
                Some((first + i, format!("| {} |", cells[..used].join(" | "))))
            })
            .collect();
        let Some((_, header)) = rows.first() else { continue };
        for (n, part) in rows.chunks(ROWS_PER_SECTION).enumerate() {
            let (a, b) = (part[0].0, part[part.len() - 1].0);
            out.push_str(&format!("\n# Sheet {name}, rows {a}-{b}\n\n"));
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
            "select", "form",
        ])
        // Addresses only dilute the text.
        .add_handler(vec!["a", "strong", "b", "em", "i", "span"], |h: &dyn Handlers, e: &htmd::Element| {
            Some(HandlerResult::from(h.walk_children(e.node, e.context).content))
        })
        .build();
    Ok(unescape_markdown(&conv.convert(src.trim_start_matches('\u{feff}'))?))
}

/// `my\_name` -> `my_name`: the text is searched, not rendered.
fn unescape_markdown(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek().is_some_and(|n| n.is_ascii_punctuation() && *n != '\\') {
            continue;
        }
        out.push(c);
    }
    out
}

// --- cache ---------------------------------------------------------------------------

/// Lines of a file as they were indexed. Converted documents are kept in
/// memory: a search looks at the files of all its results.
pub fn read_lines(rel_path: &str, path: &Path) -> Option<Arc<Vec<String>>> {
    let load = || {
        let text = read_text(rel_path, path).ok()?;
        Some(Arc::new(text.lines().map(str::to_string).collect::<Vec<_>>()))
    };
    if !is_document(rel_path) {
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
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        read_text(name, &p)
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
        assert!(matches!(read_text("x.pdf", Path::new("/nonexistent.pdf")), Err(ReadError::Io(_))));
    }
}
