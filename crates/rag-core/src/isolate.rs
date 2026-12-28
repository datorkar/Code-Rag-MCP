//! Parses PDF and Office files in a separate process.
//!
//! The parsers are third-party code fed with whatever lies in an indexed
//! folder, and a crafted file can make them overflow the stack, eat all memory
//! or never finish. None of that can be caught in-process, so the app and the
//! MCP server run `allindexmcp extract-document FILE` per document: it limits
//! its own memory and time, and if it dies only that file has no text.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::extract::{ReadError, Text};

/// First argument of `allindexmcp` that selects [`child_main`].
pub const COMMAND: &str = "extract-document";
const MAX_MEMORY: usize = 2 << 30;
const MAX_SECS: u64 = 300;
/// Bounds what many bad files can take together.
const MAX_PROCESSES: usize = 8;

static HELPER: OnceLock<PathBuf> = OnceLock::new();

/// Use this `allindexmcp` for all documents. Without it (tests, examples)
/// documents are parsed in-process.
pub fn set_helper(exe: PathBuf) {
    let _ = HELPER.set(exe);
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Text { text: String, warnings: Vec<String> },
    NoText(String),
    Io(String),
}

/// Body of the child process.
pub fn child_main(path: &Path) -> ! {
    limit_self();
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(MAX_SECS));
        std::process::exit(1);
    });
    let reply = match crate::extract::convert_file(path) {
        Ok(Text { text, warnings }) => Reply::Text { text, warnings },
        Err(ReadError::NoText(e)) => Reply::NoText(e),
        Err(ReadError::Io(e)) => Reply::Io(e.to_string()),
    };
    // The length comes last, so anything a parser prints before is ignored.
    let ok = serde_json::to_vec(&reply).is_ok_and(|mut b| {
        b.extend((b.len() as u64).to_le_bytes());
        let mut out = std::io::stdout().lock();
        out.write_all(&b).and_then(|_| out.flush()).is_ok()
    });
    std::process::exit(if ok { 0 } else { 1 });
}

fn parse_reply(out: &[u8]) -> Option<Reply> {
    let (rest, len) = out.split_last_chunk::<8>()?;
    let start = rest.len().checked_sub(usize::try_from(u64::from_le_bytes(*len)).ok()?)?;
    serde_json::from_slice(&rest[start..]).ok()
}

/// Kills the child when the caller leaves early.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One of `MAX_PROCESSES` places.
struct Place;
static PLACES: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

impl Place {
    fn take() -> Self {
        let mut n = PLACES.0.lock().unwrap();
        while *n >= MAX_PROCESSES {
            n = PLACES.1.wait(n).unwrap();
        }
        *n += 1;
        Place
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        *PLACES.0.lock().unwrap() -= 1;
        PLACES.1.notify_one();
    }
}

/// Convert a document in a child process. `None` when no helper is set.
pub(crate) fn convert(path: &Path, cancel: Option<&AtomicBool>) -> Option<Result<Text, ReadError>> {
    Some(run(HELPER.get()?, path, cancel))
}

fn run(exe: &Path, path: &Path, cancel: Option<&AtomicBool>) -> Result<Text, ReadError> {
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let interrupted = || ReadError::Io(std::io::ErrorKind::Interrupted.into());
    let _place = Place::take();
    if cancelled() {
        return Err(interrupted());
    }
    let mut cmd = Command::new(exe);
    // stdin and stdout of the MCP server belong to its agent.
    cmd.arg(COMMAND).arg(path).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    let mut child = Running(cmd.spawn()?);
    let stdout = child.0.stdout.take().expect("piped");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut out = Vec::new();
        // Larger than any escaped text; keeps a broken child from filling our memory.
        let _ = stdout.take(128 << 20).read_to_end(&mut out);
        let _ = tx.send(out);
    });
    let out = loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(out) => break out,
            Err(mpsc::RecvTimeoutError::Timeout) if cancelled() => return Err(interrupted()),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break Vec::new(),
        }
    };
    match parse_reply(&out) {
        Some(Reply::Text { text, warnings }) => Ok(Text { text, warnings }),
        Some(Reply::NoText(e)) => Err(ReadError::NoText(e)),
        Some(Reply::Io(e)) => Err(ReadError::Io(std::io::Error::other(e))),
        None => Err(ReadError::NoText("damaged, or too large or complex to read".into())),
    }
}

#[cfg(unix)]
fn limit_self() {
    let set = |what, max: usize| unsafe {
        let l = libc::rlimit { rlim_cur: max as libc::rlim_t, rlim_max: max as libc::rlim_t };
        libc::setrlimit(what, &l);
    };
    set(libc::RLIMIT_DATA, MAX_MEMORY);
    set(libc::RLIMIT_CORE, 0);
}

#[cfg(windows)]
fn limit_self() {
    use windows_sys::Win32::System::Diagnostics::Debug::{SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX};
    use windows_sys::Win32::System::JobObjects::*;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        // No crash dialog.
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = MAX_MEMORY;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        // The job lives as long as this process.
        if ok == 0 || AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
            tracing::warn!("no memory limit for document parsing");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_survives_parser_output() {
        let mut b = b"debug print".to_vec();
        let json = serde_json::to_vec(&Reply::NoText("x".into())).unwrap();
        b.extend(&json);
        b.extend((json.len() as u64).to_le_bytes());
        assert!(matches!(parse_reply(&b), Some(Reply::NoText(e)) if e == "x"));
        assert!(parse_reply(b"").is_none() && parse_reply(&[0xff; 40]).is_none());
    }
}
