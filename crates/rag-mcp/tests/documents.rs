//! Crafted documents only cost their own text: they are parsed by another
//! `allindexmcp` process with memory and time limits.

use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rag_core::extract::{read_text, Format, ReadError, Text};

fn read(p: &Path, cancel: Option<&AtomicBool>) -> Result<Text, ReadError> {
    rag_core::isolate::set_helper(PathBuf::from(env!("CARGO_BIN_EXE_allindexmcp")));
    read_text(p, Format::of(p.to_str().unwrap(), false), cancel)
}

fn pdf(objects: &[&str]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut at = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        at.push(out.len());
        write!(out, "{} 0 obj{o}\nendobj\n", i + 1).unwrap();
    }
    let xref = out.len();
    write!(out, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).unwrap();
    for a in at {
        write!(out, "{a:010} 00000 n \n").unwrap();
    }
    write!(out, "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF", objects.len() + 1).unwrap();
    out
}

/// A page that draws form `X`, which draws `forms`.
fn pdf_with_forms(forms: &[(&str, &str)]) -> Vec<u8> {
    let mut o = vec![
        "<</Type/Catalog/Pages 2 0 R>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".into(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 9 9]/Contents 4 0 R/Resources<</XObject<</X 5 0 R>>>>>>".into(),
        "<</Length 5>>stream\n/X Do\nendstream".into(),
    ];
    for (next, content) in forms {
        o.push(format!(
            "<</Type/XObject/Subtype/Form/BBox[0 0 9 9]/Resources<</XObject<</X {next}>>>>/Length {}>>stream\n{content}\nendstream",
            content.len()
        ));
    }
    pdf(&o.iter().map(String::as_str).collect::<Vec<_>>())
}

#[test]
fn normal_documents_are_read() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rag-core/tests/data");
    for (f, text) in [("Lighting.pdf", "# Page 1"), ("Combat.docx", "#"), ("Kickoff.pptx", "# Slide 1"), ("Balance.xlsx", "# Sheet Weapons")] {
        let t = read(&data.join(f), None).unwrap();
        assert!(t.text.contains(text) && t.warnings.is_empty(), "{f}: {t:?}");
    }
    assert!(matches!(read(&data.join("Scan.pdf"), None), Err(ReadError::NoText(e)) if e.contains("scanned")));
    assert!(matches!(read(&data.join("missing.pdf"), None), Err(ReadError::Io(_))));
}

#[test]
fn endless_recursion_only_costs_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("loop.pdf");
    std::fs::write(&p, pdf_with_forms(&[("5 0 R", "/X Do")])).unwrap();
    assert!(matches!(read(&p, None), Err(ReadError::NoText(_))));
}

#[test]
fn cancel_stops_a_document_that_takes_forever() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("fan.pdf");
    // Each of 40 forms draws the next one twice.
    let next: Vec<String> = (6..=45).map(|n| format!("{n} 0 R")).collect();
    let mut forms: Vec<(&str, &str)> = next.iter().map(|n| (n.as_str(), "/X Do /X Do")).collect();
    forms.push(("5 0 R", ""));
    std::fs::write(&p, pdf_with_forms(&forms)).unwrap();
    let cancel = AtomicBool::new(false);
    let t = Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_secs(2));
            cancel.store(true, Ordering::Relaxed);
        });
        assert!(matches!(read(&p, Some(&cancel)), Err(ReadError::Io(_))));
    });
    let secs = t.elapsed().as_secs_f32();
    assert!((1.9..20.0).contains(&secs), "{secs}");
}

/// A sheet that unpacks to far more than the memory limit.
#[test]
fn zip_bomb_hits_the_memory_limit() {
    let ns = r#"xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships""#;
    let rel = |id: &str, ty: &str, t: &str| {
        format!(r#"<Relationship Id="{id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/{ty}" Target="{t}"/>"#)
    };
    let rels = |s: String| format!(r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{s}</Relationships>"#);
    let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_level(Some(1));
    for (name, text) in [
        ("_rels/.rels", rels(rel("r1", "officeDocument", "xl/workbook.xml"))),
        ("xl/workbook.xml", format!(r#"<workbook {ns}><sheets><sheet name="W" sheetId="1" r:id="r1"/></sheets></workbook>"#)),
        ("xl/_rels/workbook.xml.rels", rels(rel("r1", "worksheet", "worksheets/sheet1.xml") + &rel("r2", "sharedStrings", "sharedStrings.xml"))),
        ("xl/worksheets/sheet1.xml", format!(r#"<worksheet {ns}><sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>"#)),
    ] {
        z.start_file(name, opts).unwrap();
        z.write_all(text.as_bytes()).unwrap();
    }
    z.start_file("xl/sharedStrings.xml", opts).unwrap();
    write!(z, "<sst {ns}><si><t>").unwrap();
    let mb = vec![b'A'; 1 << 20];
    for _ in 0..2600 {
        z.write_all(&mb).unwrap();
    }
    write!(z, "</t></si></sst>").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bomb.xlsx");
    std::fs::write(&p, z.finish().unwrap().into_inner()).unwrap();
    assert!(matches!(read(&p, None), Err(ReadError::NoText(_))));
}
