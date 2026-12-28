//! Coding agents the MCP server can be connected to, and how each one stores
//! its user-wide MCP servers.
//!
//! Most agents read a JSON or TOML file. Those are edited in place: only our
//! own entry changes, everything else (including TOML comments) is kept, and a
//! file that can't be parsed is never written. Claude Code keeps its servers in
//! a large state file, so that one goes through its CLI.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::agents_md::MCP_SERVER_NAME as NAME;
use crate::paths::write_atomic;

/// How an agent stores a server.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    /// `claude mcp add`; read back from `.claude.json`.
    ClaudeCli,
    /// `{"mcpServers": {name: {command, args}}}`
    McpServers,
    /// The same, plus `type` and the `tools` allow-list Copilot needs.
    Copilot,
    /// Visual Studio: `{"servers": {name: {type, command, args}}}`
    Servers,
    /// `mcp.<name>`, `command` is an array. Version 2 reads this too; its own
    /// layout (`mcp.servers.<name>`) is used when the file already has it.
    OpenCode,
    /// `[mcp_servers.<name>]`
    CodexToml,
}

struct Agent {
    id: &'static str,
    name: &'static str,
    /// Products that share the configuration.
    covers: &'static str,
    /// What to do so the agent notices the change.
    reload: &'static str,
    format: Format,
}

/// Most used first (Stack Overflow Developer Survey 2026), then the ones
/// common in game development. Ids stay the same when a product is renamed.
const AGENTS: &[Agent] = &[
    Agent { id: "claude-code", name: "Claude Code", covers: "Terminal, IDE extensions and desktop app", reload: "Restart Claude Code sessions", format: Format::ClaudeCli },
    Agent { id: "copilot", name: "GitHub Copilot", covers: "VS Code and Copilot CLI", reload: "Restart VS Code or Copilot CLI", format: Format::Copilot },
    Agent { id: "codex", name: "OpenAI Codex", covers: "CLI, IDE extension and ChatGPT desktop app", reload: "Restart Codex", format: Format::CodexToml },
    Agent { id: "cursor", name: "Grok Build (Cursor)", covers: "Desktop app and terminal", reload: "Restart Grok Build", format: Format::McpServers },
    Agent { id: "antigravity", name: "Google Antigravity", covers: "IDE and CLI", reload: "Restart Antigravity", format: Format::McpServers },
    Agent { id: "gemini", name: "Gemini Code Assist", covers: "Being retired by Google; replaced by Antigravity", reload: "Restart VS Code or Gemini CLI", format: Format::McpServers },
    Agent { id: "opencode", name: "OpenCode", covers: "All projects", reload: "Restart OpenCode", format: Format::OpenCode },
    Agent { id: "junie", name: "JetBrains Air / Junie", covers: "Agents in Rider, CLion and other JetBrains IDEs", reload: "Start a new session in Air or Junie CLI", format: Format::McpServers },
    Agent { id: "visual-studio", name: "Visual Studio", covers: "GitHub Copilot in Visual Studio 2022 and 2026", reload: "Restart Visual Studio, then enable the tools in Copilot Chat", format: Format::Servers },
    Agent { id: "windsurf", name: "Devin Desktop (Windsurf)", covers: "Desktop app and Devin CLI", reload: "Restart the app", format: Format::McpServers },
    Agent { id: "claude-desktop", name: "Claude Desktop", covers: "Chat app", reload: "Quit Claude Desktop from the tray and start it again", format: Format::McpServers },
];

/// No longer sold; companies with a running subscription can still use them.
const RETIRED: &[&str] = &["gemini"];

fn agent(id: &str) -> Result<&'static Agent> {
    AGENTS.iter().find(|a| a.id == id).ok_or_else(|| anyhow!("unknown agent '{id}'"))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStatus {
    NotConnected,
    Connected,
    /// Registered with another path (the app was moved or reinstalled).
    Outdated,
    /// The configuration can't be read; see `problem`.
    Unreadable,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentInfo {
    pub id: String,
    pub name: String,
    pub covers: String,
    /// Installed on this PC, as far as we can tell.
    pub detected: bool,
    pub status: AgentStatus,
    pub problem: Option<String>,
    /// Files changed by connecting (empty: the agent's own CLI is used).
    pub files: Vec<String>,
    /// Command or configuration text for doing it by hand.
    pub manual: String,
}

/// Folders the agents' files are looked up in.
#[derive(Debug, Clone, Default)]
pub struct AgentEnv {
    pub home: PathBuf,
    /// `%APPDATA%` / `~/.config`
    pub config: PathBuf,
    /// `%LOCALAPPDATA%` / `~/.local/share`
    pub local: PathBuf,
    pub path: Vec<PathBuf>,
    pub claude_config_dir: Option<PathBuf>,
    pub codex_home: Option<PathBuf>,
    pub copilot_home: Option<PathBuf>,
    pub xdg_config_home: Option<PathBuf>,
}

impl AgentEnv {
    pub fn current() -> Result<Self> {
        let var = |k: &str| std::env::var_os(k).map(PathBuf::from).filter(|p| p.is_absolute());
        let home = dirs::home_dir().context("could not determine the home folder")?;
        Ok(Self {
            config: dirs::config_dir().unwrap_or_else(|| home.join(".config")),
            local: dirs::data_local_dir().unwrap_or_else(|| home.join(".local/share")),
            // Only absolute entries: never run something from the current folder.
            path: std::env::var_os("PATH")
                .map(|p| std::env::split_paths(&p).filter(|d| d.is_absolute()).collect())
                .unwrap_or_default(),
            claude_config_dir: var("CLAUDE_CONFIG_DIR"),
            codex_home: var("CODEX_HOME"),
            copilot_home: var("COPILOT_HOME"),
            xdg_config_home: var("XDG_CONFIG_HOME"),
            home,
        })
    }

    /// Find a CLI (on Windows also the npm shim), so it is started directly
    /// rather than through a shell.
    fn find(&self, cli: &str) -> Option<PathBuf> {
        let names: Vec<String> = if cfg!(windows) {
            ["exe", "cmd", "bat"].iter().map(|e| format!("{cli}.{e}")).collect()
        } else {
            vec![cli.to_string()]
        };
        // `~/.local/bin`: native installers use it, and it may not be on PATH yet.
        let own = self.home.join(".local").join("bin");
        self.path
            .iter()
            .chain(std::iter::once(&own))
            .flat_map(|d| names.iter().map(move |n| d.join(n)))
            .find(|p| p.is_file())
    }

    fn opencode_dir(&self) -> PathBuf {
        self.xdg_config_home.clone().unwrap_or_else(|| self.home.join(".config")).join("opencode")
    }

    /// Store/MSIX installs of Claude Desktop see a private copy of `%APPDATA%`.
    fn claude_desktop_dirs(&self) -> [PathBuf; 2] {
        let package = self.local.join("Packages").join("Claude_pzs8sxrjxfjjc");
        [package.join("LocalCache").join("Roaming").join("Claude"), self.config.join("Claude")]
    }

    /// Files holding the agent's user-wide servers. All of them are changed.
    fn files(&self, a: &Agent) -> Vec<PathBuf> {
        let h = &self.home;
        match a.id {
            "claude-code" => vec![self.claude_config_dir.as_ref().unwrap_or(h).join(".claude.json")],
            "copilot" => vec![self.copilot_home.clone().unwrap_or_else(|| h.join(".copilot")).join("mcp-config.json")],
            "codex" => vec![self.codex_home.clone().unwrap_or_else(|| h.join(".codex")).join("config.toml")],
            "cursor" => vec![h.join(".cursor").join("mcp.json")],
            "antigravity" => vec![h.join(".gemini").join("config").join("mcp_config.json")],
            "gemini" => vec![h.join(".gemini").join("settings.json")],
            // Air passes its servers to every agent it runs; Junie CLI only reads
            // its own file. Junie uses the latter when both have our server.
            "junie" => [".jetbrains", ".junie"].iter().map(|d| h.join(d).join("mcp").join("mcp.json")).collect(),
            "visual-studio" => vec![h.join(".mcp.json")],
            "opencode" => {
                let d = self.opencode_dir();
                let jsonc = d.join("opencode.jsonc");
                vec![if jsonc.exists() { jsonc } else { d.join("opencode.json") }]
            }
            "windsurf" => {
                let old = h.join(".codeium").join("windsurf");
                let mut v = vec![self.config.join("devin").join("mcp_config.json")];
                // Versions from before the rename to Devin.
                if old.is_dir() {
                    v.push(old.join("mcp_config.json"));
                }
                v
            }
            "claude-desktop" => {
                const FILE: &str = "claude_desktop_config.json";
                let [private, normal] = self.claude_desktop_dirs();
                // Without a private file the app reads the normal one; creating
                // a private one would hide it.
                let use_private = private.join(FILE).exists() || (private.is_dir() && !normal.join(FILE).exists());
                vec![if use_private { private } else { normal }.join(FILE)]
            }
            _ => unreachable!("agent without files"),
        }
    }

    fn detected(&self, a: &Agent) -> bool {
        let h = &self.home;
        match a.id {
            "claude-code" => self.find("claude").is_some(),
            "copilot" => self.find("copilot").is_some() || self.config.join("Code").is_dir() || h.join(".copilot").is_dir(),
            "codex" => self.find("codex").is_some() || self.files(a)[0].parent().is_some_and(Path::is_dir),
            "cursor" => h.join(".cursor").is_dir() || self.config.join("Cursor").is_dir(),
            "antigravity" => {
                self.find("agy").is_some() || ["config", "antigravity"].iter().any(|d| h.join(".gemini").join(d).is_dir())
            }
            "gemini" => self.find("gemini").is_some() || self.files(a)[0].is_file(),
            "opencode" => self.find("opencode").is_some() || self.opencode_dir().is_dir(),
            "junie" => [".jetbrains", ".junie"].iter().any(|d| h.join(d).is_dir()) || self.config.join("JetBrains").is_dir(),
            // One folder per installed version ("17.0_1a2b3c4d").
            "visual-studio" => std::fs::read_dir(self.local.join("Microsoft").join("VisualStudio"))
                .into_iter()
                .flatten()
                .flatten()
                .any(|e| ["17.", "18."].iter().any(|v| e.file_name().to_string_lossy().starts_with(v))),
            "windsurf" => {
                h.join(".codeium").join("windsurf").is_dir()
                    || ["devin", "Windsurf"].iter().any(|d| self.config.join(d).is_dir())
            }
            "claude-desktop" => self.claude_desktop_dirs().iter().any(|d| d.is_dir()),
            _ => false,
        }
    }

    /// Every supported agent, installed ones first. Retired ones are only
    /// listed when they are still installed.
    pub fn list(&self, exe: &Path) -> Vec<AgentInfo> {
        let in_use = |i: &AgentInfo| i.detected || i.status != AgentStatus::NotConnected;
        let mut v: Vec<_> = AGENTS.iter().map(|a| self.info(a, exe)).collect();
        v.retain(|i| in_use(i) || !RETIRED.contains(&i.id.as_str()));
        v.sort_by_key(|i| !in_use(i));
        v
    }

    fn info(&self, a: &Agent, exe: &Path) -> AgentInfo {
        let files = self.files(a);
        let (status, problem) = match self.status(a, &files, exe) {
            Ok(s) => (s, None),
            Err(e) => (AgentStatus::Unreadable, Some(format!("{e:#}"))),
        };
        AgentInfo {
            id: a.id.into(),
            name: a.name.into(),
            covers: a.covers.into(),
            detected: self.detected(a),
            status,
            problem,
            files: if a.format == Format::ClaudeCli {
                Vec::new()
            } else {
                files.iter().map(|f| f.display().to_string()).collect()
            },
            manual: manual(a, exe),
        }
    }

    fn status(&self, a: &Agent, files: &[PathBuf], exe: &Path) -> Result<AgentStatus> {
        let mut found = Vec::new();
        for f in files {
            found.push(registered(a.format, &read(f)?).with_context(|| f.display().to_string())?);
        }
        Ok(if found.iter().all(Option::is_none) {
            AgentStatus::NotConnected
        } else if found.iter().all(|c| c.as_deref().is_some_and(|c| same_path(c, exe))) {
            AgentStatus::Connected
        } else {
            AgentStatus::Outdated
        })
    }

    /// Register the MCP server for all of the agent's projects. Returns what
    /// the user should do next.
    pub fn connect(&self, id: &str, exe: &Path) -> Result<String> {
        let a = agent(id)?;
        if !exe.is_file() {
            bail!("allindexmcp executable not found at {}", exe.display());
        }
        if a.format == Format::ClaudeCli {
            let exe = exe.to_str().context("the app's folder has an unsupported name")?;
            // Replaces an existing registration (ignore "not found").
            let _ = self.run("claude", &["mcp", "remove", "--scope", "user", NAME]);
            self.run("claude", &["mcp", "add", "--transport", "stdio", "--scope", "user", NAME, "--", exe])?;
        } else {
            self.edit(a, |text| with_entry(a.format, text, exe))?;
        }
        Ok(format!("{} is connected. {} to load it.", a.name, a.reload))
    }

    pub fn disconnect(&self, id: &str) -> Result<String> {
        let a = agent(id)?;
        if a.format == Format::ClaudeCli {
            self.run("claude", &["mcp", "remove", "--scope", "user", NAME])?;
        } else {
            self.edit(a, |text| without_entry(a.format, text))?;
        }
        Ok(format!("{} is disconnected. {} to apply it.", a.name, a.reload))
    }

    /// Change all of an agent's files, or none if one can't be parsed.
    fn edit(&self, a: &Agent, change: impl Fn(&str) -> Result<String>) -> Result<()> {
        let mut todo = Vec::new();
        for f in self.files(a) {
            let old = read(&f)?;
            let new = change(&old)
                .with_context(|| format!("{} was not changed; add the server by hand", f.display()))?;
            if new != old {
                todo.push((f, new));
            }
        }
        for (f, new) in todo {
            // Keep a linked file (dotfiles) a link.
            let f = std::fs::canonicalize(&f).unwrap_or(f);
            let dir = f.parent().context("no parent folder")?;
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            let mode = std::fs::metadata(&f).ok().map(|m| m.permissions());
            if mode.as_ref().is_some_and(|m| m.readonly()) {
                bail!("{} is read-only", f.display());
            }
            write_atomic(&f, new.as_bytes())?;
            if let Some(m) = mode {
                let _ = std::fs::set_permissions(&f, m);
            }
        }
        Ok(())
    }

    fn run(&self, cli: &str, args: &[&str]) -> Result<String> {
        let exe = self
            .find(cli)
            .with_context(|| format!("`{cli}` was not found. Is it installed and on PATH?"))?;
        let mut c = std::process::Command::new(exe);
        c.args(args).stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            // Rust escapes arguments for .cmd/.bat targets safely (and refuses
            // ones it cannot escape), so no `cmd /C` string is built here.
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            c.creation_flags(CREATE_NO_WINDOW);
        }
        let out = c.output().with_context(|| format!("could not run `{cli}`"))?;
        let text = |b: &[u8]| String::from_utf8_lossy(b).trim().to_string();
        if !out.status.success() {
            bail!("`{cli} {}` failed: {} {}", args[..args.len().min(2)].join(" "), text(&out.stdout), text(&out.stderr));
        }
        Ok(text(&out.stdout))
    }
}

/// A missing file is empty. Windows editors may add a byte order mark.
fn read(f: &Path) -> Result<String> {
    match std::fs::read_to_string(f) {
        Ok(s) => Ok(s.strip_prefix('\u{feff}').map(str::to_string).unwrap_or(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e).with_context(|| format!("reading {}", f.display())),
    }
}

fn same_path(a: &str, b: &Path) -> bool {
    let norm = |s: &str| if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s.to_string() };
    norm(a) == norm(&b.to_string_lossy())
}

/// Servers someone can paste into any other MCP client.
pub fn generic_config(exe: &Path) -> String {
    with_entry(Format::McpServers, "", exe).unwrap_or_default()
}

fn manual(a: &Agent, exe: &Path) -> String {
    match a.format {
        Format::ClaudeCli => {
            format!("claude mcp add --transport stdio --scope user {NAME} -- \"{}\"", exe.display())
        }
        f => with_entry(f, "", exe).unwrap_or_default(),
    }
}

fn parse_json(text: &str) -> Result<Map<String, Value>> {
    if text.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(text) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => bail!("the file is not a JSON object"),
        Err(e) => bail!("the file has comments or isn't valid JSON ({e})"),
    }
}

fn parse_toml(text: &str) -> Result<toml_edit::DocumentMut> {
    text.parse().map_err(|e| anyhow!("the file isn't valid TOML ({e})"))
}

/// The path of the object holding the servers.
fn server_keys(format: Format, root: &Map<String, Value>) -> &'static [&'static str] {
    match format {
        Format::Servers => &["servers"],
        Format::OpenCode => {
            // `servers` with a `type` would be a v1 server of that name.
            let v2 = root.get("mcp").and_then(|m| m.get("servers")).is_some_and(|s| s.get("type").is_none_or(Value::is_object));
            if v2 { &["mcp", "servers"] } else { &["mcp"] }
        }
        _ => &["mcpServers"],
    }
}

/// The command our server is registered with, if it is.
fn registered(format: Format, text: &str) -> Result<Option<String>> {
    if format == Format::CodexToml {
        let doc = parse_toml(text)?;
        let entry = doc.get("mcp_servers").and_then(|s| s.get(NAME));
        return Ok(entry.map(|e| e.get("command").and_then(|c| c.as_str()).unwrap_or_default().to_string()));
    }
    let root = parse_json(text)?;
    let mut keys = server_keys(format, &root).iter();
    let servers = keys.next().and_then(|k| root.get(*k));
    let servers = keys.fold(servers, |v, k| v.and_then(|v| v.get(*k)));
    Ok(servers.and_then(|s| s.get(NAME)).map(|e| {
        let c = &e["command"];
        c.as_str().or_else(|| c[0].as_str()).unwrap_or_default().to_string()
    }))
}

/// `text` with our server added or updated. Other options the user set on the
/// entry (environment, tool approvals, ...) stay.
fn with_entry(format: Format, text: &str, exe: &Path) -> Result<String> {
    let exe = exe.to_str().context("the app's folder has an unsupported name")?;
    if format == Format::CodexToml {
        let mut doc = parse_toml(text)?;
        let servers = doc.entry("mcp_servers").or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true); // no empty [mcp_servers] header
            toml_edit::Item::Table(t)
        });
        let inline = servers.is_inline_table();
        let servers = servers.as_table_like_mut().context("`mcp_servers` is not a table")?;
        let entry = servers.entry(NAME).or_insert_with(|| {
            if inline {
                toml_edit::value(toml_edit::InlineTable::new())
            } else {
                toml_edit::table()
            }
        });
        let entry = entry.as_table_like_mut().with_context(|| format!("`mcp_servers.{NAME}` is not a table"))?;
        entry.insert("command", toml_edit::value(exe));
        entry.insert("args", toml_edit::value(toml_edit::Array::new()));
        return Ok(doc.to_string());
    }

    let mut root = parse_json(text)?;
    let fields = match format {
        Format::Copilot => json!({ "type": "stdio", "command": exe, "args": [], "tools": ["*"] }),
        Format::Servers => json!({ "type": "stdio", "command": exe, "args": [] }),
        Format::OpenCode => json!({ "type": "local", "command": [exe] }),
        _ => json!({ "command": exe, "args": [] }),
    };
    let keys = server_keys(format, &root);
    let mut at = &mut root;
    for k in keys.iter().chain([&NAME]) {
        at = at
            .entry(k.to_string())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .with_context(|| format!("`{k}` is not an object"))?;
    }
    for (k, v) in fields.as_object().into_iter().flatten() {
        // A narrowed-down tool list is the user's choice.
        if k != "tools" || !at.contains_key(k) {
            at.insert(k.clone(), v.clone());
        }
    }
    to_json(&root)
}

fn without_entry(format: Format, text: &str) -> Result<String> {
    if registered(format, text)?.is_none() {
        return Ok(text.to_string());
    }
    if format == Format::CodexToml {
        let mut doc = parse_toml(text)?;
        if let Some(t) = doc.get_mut("mcp_servers").and_then(|s| s.as_table_like_mut()) {
            t.remove(NAME);
        }
        return Ok(doc.to_string());
    }
    let mut root = parse_json(text)?;
    let keys = server_keys(format, &root);
    let mut at = Some(&mut root);
    for k in keys {
        at = at.and_then(|m| m.get_mut(*k)).and_then(Value::as_object_mut);
    }
    if let Some(m) = at {
        m.shift_remove(NAME); // keeps the order of the others
    }
    to_json(&root)
}

fn to_json(root: &Map<String, Value>) -> Result<String> {
    Ok(serde_json::to_string_pretty(root)? + "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> (tempfile::TempDir, AgentEnv, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let home = d.path().to_path_buf();
        let exe = home.join("allindexmcp");
        std::fs::write(&exe, "").unwrap();
        let e = AgentEnv { config: home.join("Roaming"), local: home.join("Local"), home, ..Default::default() };
        (d, e, exe)
    }

    fn put(p: PathBuf, text: &str) -> PathBuf {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn connect_and_disconnect_every_file_agent() {
        let (_d, env, exe) = env();
        for a in AGENTS.iter().filter(|a| a.format != Format::ClaudeCli) {
            let status = || env.info(a, &exe).status;
            assert_eq!(status(), AgentStatus::NotConnected, "{}", a.id);
            env.connect(a.id, &exe).unwrap();
            assert_eq!(status(), AgentStatus::Connected, "{}", a.id);
            // What is written equals the text shown for doing it by hand.
            for f in env.files(a) {
                assert_eq!(std::fs::read_to_string(f).unwrap(), manual(a, &exe), "{}", a.id);
            }
            assert_eq!(env.info(a, Path::new("/moved/allindexmcp")).status, AgentStatus::Outdated);
            env.connect(a.id, &exe).unwrap();
            env.disconnect(a.id).unwrap();
            assert_eq!(status(), AgentStatus::NotConnected, "{}", a.id);
        }
        assert!(env.connect("cursor", Path::new("/missing")).is_err());
        assert!(env.connect("nope", &exe).is_err());
    }

    #[test]
    fn everything_else_in_the_file_is_kept() {
        let (_d, env, exe) = env();
        let json = "{\n  \"zeta\": 1,\n  \"mcpServers\": {\n    \"other\": {\n      \"url\": \"https://x\"\n    }\n  },\n  \"alpha\": [\n    true\n  ]\n}\n";
        let f = put(env.home.join(".gemini/settings.json"), &format!("\u{feff}{json}"));
        env.connect("gemini", &exe).unwrap();
        env.disconnect("gemini").unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), json, "order and other servers unchanged");

        let toml = "# my settings\nmodel = \"x\" # fast\n\n[mcp_servers.docs]\ncommand = \"npx\"\n\n[tui]\ntheme = \"dark\"\n";
        let f = put(env.home.join(".codex/config.toml"), toml);
        env.connect("codex", &exe).unwrap();
        let t = std::fs::read_to_string(&f).unwrap();
        assert!(t.contains("# my settings\nmodel = \"x\" # fast") && t.contains("[mcp_servers.all-index]"), "{t}");
        env.disconnect("codex").unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), toml);
        // Inline tables are valid too.
        put(f.clone(), "mcp_servers = { docs = { command = \"npx\" } }\n");
        env.connect("codex", &exe).unwrap();
        assert_eq!(env.info(agent("codex").unwrap(), &exe).status, AgentStatus::Connected);
    }

    #[test]
    fn options_on_our_entry_survive_an_update() {
        let (_d, env, exe) = env();
        let f = put(
            env.home.join(".copilot/mcp-config.json"),
            r#"{"mcpServers":{"all-index":{"command":"C:\\old.exe","tools":["search_index"],"env":{"A":"b"}}}}"#,
        );
        env.connect("copilot", &exe).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
        let e = &v["mcpServers"][NAME];
        assert_eq!((&e["env"]["A"], &e["tools"]), (&json!("b"), &json!(["search_index"])));
        assert_eq!(e["command"], json!(exe.to_str().unwrap()));
    }

    #[test]
    fn unreadable_files_are_left_alone() {
        let (_d, env, exe) = env();
        for (id, file, text) in [
            ("cursor", ".cursor/mcp.json", "{\n  // mine\n  \"mcpServers\": {}\n}"),
            ("junie", ".junie/mcp/mcp.json", r#"{"mcpServers": []}"#),
            ("visual-studio", ".mcp.json", "[]"),
            ("codex", ".codex/config.toml", "model = "),
        ] {
            let f = put(env.home.join(file), text);
            let e = format!("{:#}", env.connect(id, &exe).unwrap_err());
            assert!(e.contains("was not changed"), "{e}");
            assert_eq!(std::fs::read_to_string(f).unwrap(), text);
        }
        let i = env.info(agent("cursor").unwrap(), &exe);
        assert!(i.status == AgentStatus::Unreadable && i.problem.unwrap().contains("comments"));
        // Two files: a broken one means neither is written.
        put(env.home.join(".codeium/windsurf/mcp_config.json"), "{ broken");
        assert!(env.connect("windsurf", &exe).is_err());
        assert!(!env.config.join("devin").exists());
    }

    #[test]
    fn opencode_follows_the_layout_in_use() {
        let exe = Path::new("/x/allindexmcp");
        for (text, keys) in [
            ("", "/mcp"),
            (r#"{"mcp":{"a":{"type":"local","command":["a"]}}}"#, "/mcp"),
            (r#"{"mcp":{"servers":{"type":"local","command":["a"]}}}"#, "/mcp"),
            (r#"{"mcp":{"servers":{}}}"#, "/mcp/servers"),
        ] {
            let new = with_entry(Format::OpenCode, text, exe).unwrap();
            let v: Value = serde_json::from_str(&new).unwrap();
            assert!(v.pointer(&format!("{keys}/{NAME}")).is_some(), "{new}");
            assert_eq!(registered(Format::OpenCode, &new).unwrap().as_deref(), Some("/x/allindexmcp"));
            assert_eq!(registered(Format::OpenCode, &without_entry(Format::OpenCode, &new).unwrap()).unwrap(), None);
        }
    }

    #[test]
    fn claude_desktop_store_install() {
        let (_d, env, _) = env();
        let a = agent("claude-desktop").unwrap();
        let [private, normal] = env.claude_desktop_dirs();
        assert!(!env.detected(a));
        std::fs::create_dir_all(&private).unwrap();
        assert!(env.detected(a) && env.files(a)[0].starts_with(&private));
        put(normal.join("claude_desktop_config.json"), "{}");
        assert!(env.files(a)[0].starts_with(&normal), "must not hide the existing file");
        put(private.join("claude_desktop_config.json"), "{}");
        assert!(env.files(a)[0].starts_with(&private));
    }

    #[test]
    fn installed_agents_come_first() {
        let (_d, env, exe) = env();
        std::fs::create_dir_all(env.local.join("Microsoft/VisualStudio/18.0_ab12")).unwrap();
        let l = env.list(&exe);
        assert_eq!((l[0].id.as_str(), l[1].id.as_str()), ("visual-studio", "claude-code"));
        assert!(l.len() == AGENTS.len() - 1 && l.iter().all(|i| i.id != "gemini"), "retired and not installed");
        put(env.home.join(".gemini/settings.json"), "{}");
        assert_eq!(env.list(&exe)[0].id, "gemini");
    }

    /// 0.3.0 only wrote Junie's own file.
    #[test]
    fn junie_connections_are_extended_to_air() {
        let (_d, env, exe) = env();
        let a = agent("junie").unwrap();
        let old = put(env.home.join(".junie/mcp/mcp.json"), &manual(a, &exe));
        assert_eq!(env.info(a, &exe).status, AgentStatus::Outdated);
        env.connect("junie", &exe).unwrap();
        assert_eq!(env.info(a, &exe).status, AgentStatus::Connected);
        assert_eq!(std::fs::read_to_string(old).unwrap(), manual(a, &exe));
        assert!(env.home.join(".jetbrains/mcp/mcp.json").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn claude_code_goes_through_its_cli() {
        use std::os::unix::fs::PermissionsExt;
        let (_d, env, exe) = env();
        let a = agent("claude-code").unwrap();
        assert!(!env.detected(a));
        assert!(env.connect("claude-code", &exe).unwrap_err().to_string().contains("not found"));
        let log = env.home.join("log");
        let cli = put(env.home.join(".local/bin/claude"), &format!("#!/bin/sh\necho \"$@\" >> '{}'\n[ $2 = add ]\n", log.display()));
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        env.connect("claude-code", &exe).unwrap();
        assert!(std::fs::read_to_string(&log).unwrap().ends_with(&format!("--scope user {NAME} -- {}\n", exe.display())));
        put(env.home.join(".claude.json"), &format!(r#"{{"mcpServers":{{"{NAME}":{{"command":"{}"}}}}}}"#, exe.display()));
        assert_eq!(env.info(a, &exe).status, AgentStatus::Connected);
        assert!(env.disconnect("claude-code").is_err(), "CLI errors are reported");
    }

    #[cfg(unix)]
    #[test]
    fn links_and_permissions_are_kept() {
        use std::os::unix::fs::PermissionsExt;
        let (_d, env, exe) = env();
        let real = put(env.home.join("dotfiles/mcp.json"), "{}");
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::create_dir_all(env.home.join(".cursor")).unwrap();
        let link = env.home.join(".cursor/mcp.json");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        env.connect("cursor", &exe).unwrap();
        assert!(link.symlink_metadata().unwrap().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains(NAME));
        assert_eq!(std::fs::metadata(&real).unwrap().permissions().mode() & 0o777, 0o600);
    }
}
