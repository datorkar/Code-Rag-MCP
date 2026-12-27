//! Print the text that would be indexed: `cargo run --example extract --features bundled -- FILE...`
fn main() {
    for f in std::env::args().skip(1) {
        let t = std::time::Instant::now();
        let r = rag_core::extract::read_text(&f, std::path::Path::new(&f));
        println!("==== {f} ({:.2}s)", t.elapsed().as_secs_f32());
        match r {
            Ok(s) => println!("{s}"),
            Err(e) => println!("!! {e}"),
        }
    }
}
