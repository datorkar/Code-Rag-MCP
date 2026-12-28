# All-Index

Fast, private semantic search in your **code and documents** for AI agents such as Claude Code, GitHub Copilot, Codex and Grok Build (formerly Cursor). Point it at your folders (an Unreal project, the engine source, design documents, an exported wiki), and your agent can search them by meaning and by name instead of grepping through millions of lines, or not finding anything in PDF and Office files at all. Indexing and search run on your own GPU or CPU, and the index stays on your PC. The agent only receives the excerpts it searches for.

> Building it yourself or contributing? See [DEVELOPERS.md](DEVELOPERS.md).

## What you get

- **A desktop app** to add folders, build indexes and watch progress.
- **A search tool for your agents** (an MCP server). They call it with questions like *"where is the walking movement calculated"* or *"UCharacterMovementComponent PhysWalking"* and get the most relevant code with file paths, line numbers and the enclosing class/function. For documents they get the page, slide, sheet or heading.
- **Indexes that stay current.** Only changed files are re-processed, and small changes are picked up in the background when an agent searches.

## Requirements

- Windows 11, 64-bit. GPU acceleration uses Windows ML (any DirectX 12 GPU); on 24H2 or later the app can also download vendor-specific GPU/NPU providers.
- About 1 GB free space for the app and a model, plus index space (roughly 1–2 GB for a full Unreal Engine source index).
- A coding agent that supports MCP servers, see [Supported agents](#supported-agents).

## Install

1. Download `AllIndex_<version>_x64-setup.exe` from the [latest release](https://github.com/datorkar/Code-Rag-MCP/releases/latest) and run it.
   Windows SmartScreen may warn because the installer is not signed by a certificate authority: choose *More info → Run anyway*.
2. Start **All-Index**.
3. Click **Connect agents** and press **Connect** next to the agents you use, then restart them.

The app updates itself: when a new version is out you'll see a banner with **Install & restart**. Turn the daily check off, or check manually, under **Settings → Updates**.

## Quick start

On first launch a short **setup** walks you through it: it detects your CPU, memory and GPU, offers to download the GPU/NPU providers for your hardware, recommends a model and resource settings that fit (for example a smaller, faster model on laptops with integrated graphics), and connects your coding agents. You can run it again from **Settings → Run setup again**.

1. **+ Add index** → choose what is in the folder (source code, documents or both), pick the root folder and give it a name. The ID (e.g. `my-game`) is what agents use to refer to it.
2. Pick file types, and optionally the **folders to include** (for example `src` or `packages/**/src`; **Add folder…** picks one inside the root) plus folders to ignore. A **preset** fills in all three: *All code* (the default), C/C++, C#, Java/Kotlin, Python, Rust, web, Unreal Engine 5 or documents. **Save current…** keeps your own selection as a button for the next index. `.gitignore` is respected automatically. The dialog counts the matching files while you edit, so you can see what will be indexed.
3. **Create & index.** The first build of a large codebase takes a while (the progress drawer shows downloads, files, chunks and time left); later updates only process changed files. The PC stays awake during a build, several builds run one after the other, and a stopped build continues where it was with **Index now**.
4. **Search** (on the card, or Ctrl+F) shows the same results your agents get, so you can check an index yourself.
5. Ask your agent about your code or documents. It calls `list_indexes` and `search_index` by itself. To make it reliable, click **AGENTS.md** on the index card and paste the paragraph into your project's `AGENTS.md` / `CLAUDE.md`.

## Supported agents

**Connect agents** lists the agents found on your PC first. *Connect* adds the search tool for all your projects, *Disconnect* removes it. All agents share the same indexes.

| Agent | Also covers |
|---|---|
| **Claude Code** | Terminal, IDE extensions, desktop app |
| **GitHub Copilot** | VS Code, Copilot CLI |
| **OpenAI Codex** | CLI, IDE extension, ChatGPT desktop app |
| **Grok Build** (formerly Cursor) | Desktop app, terminal |
| **Google Antigravity** | IDE, CLI |
| **OpenCode** | |
| **JetBrains Air / Junie** | Agents in Rider, CLion and other JetBrains IDEs, Junie CLI |
| **Visual Studio** | GitHub Copilot in Visual Studio 2022 and 2026 |
| **Devin Desktop** (formerly Windsurf) | Devin CLI |
| **Claude Desktop** | |

Gemini Code Assist and Gemini CLI are being retired by Google, so they are only listed when they are still installed. Use Antigravity instead.

The app only changes its own entry in an agent's settings. If it can't read the file (for example because it contains comments), it leaves it alone and shows what to add under **Details**. For any other tool that supports local MCP servers, copy the configuration under **Another agent or tool**.

## Documents

Choose **Documents** or **Code and documents** when you add an index. These formats are converted to text:

| Format | A result names |
|---|---|
| **PDF** | the page |
| **Word** (`.docx`, `.docm`) | the headings above it |
| **PowerPoint** (`.pptx`, `.pptm`) | the slide and its title; speaker notes are included |
| **Excel** (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`) | the sheet and rows |
| **HTML** (e.g. an exported wiki) | the headings above it; menus and footers are left out. In a *Source code* index, HTML stays source code |
| **Markdown** | the headings above it, and lines |

Any other text file (`.txt`, `.rst`, `.csv`, …) works too: add its extension.

- **Languages:** the default models for documents are multilingual. You can ask in one language and find text in another.
- **Not readable:** scanned PDFs (there is no text recognition), password-protected files and the old `.doc` / `.ppt` formats. The app tells you how many files had no usable text after a build.
- **Size:** documents up to 200 MB are indexed, with at most 8 MB of text each.

## GPU acceleration

Click **GPU** in the header to see which devices are available and to download Windows ML providers for your hardware (NVIDIA TensorRT-RTX, AMD, Intel OpenVINO, Qualcomm). Without them the app uses DirectML or the CPU.

**Settings → Execution provider:** *Auto* (best available GPU) · *GPU* · *NPU* (experimental) · *DirectML* · *CPU*.

A GPU is typically 10–30× faster than the CPU for building indexes. Searching is fast either way.

## Choosing a model

Each index has its own embedding model (the AI that turns text into searchable vectors). The recommended ones:

| Model | Best for |
|---|---|
| **jina-embeddings-v2-base-code** (default) | Trained on code. The best all-round choice. |
| **bge-small-en-v1.5** | About 5× faster and small. Huge codebases or laptops; slightly less precise. |
| **gte-base-en-v1.5** | Strong general retrieval, good for mixed code + English docs. |
| **modernbert-embed-large** | Highest quality for code and English text, slowest. |
| **bge-m3** (default for documents) | Documents in any language, also mixed with code. Large: use it with a GPU. |
| **multilingual-e5-small** | Documents in any language on laptops and PCs without a GPU. |

All other supported models are listed below these. Models download automatically on first use. Changing an index's model requires one full rebuild (the app offers it).

**Precision** (per index): *Standard* (full quality, uses FP16 on GPU automatically) or *INT8* (about 1.4× faster on CPU; about 1 in 10 top results differ).

## Settings worth knowing

- **Resource use while indexing:**
  - *Auto*: low priority; laptops and integrated GPUs use *Low*.
  - *Low*: keeps the PC responsive by leaving a CPU core free and using small batches.
  - *Max*: full speed.
- **Reranker:** a second model re-scores the top results for better ranking. It adds about 100–300 ms per search on GPU and is on by default.
- **Auto-sync limit:** when an agent searches, up to this many changed files are re-indexed in the background. Larger changes are left for **Index now** in the app.
- **Excerpt length:** how many lines of each result the agent gets.

Per index (**Settings** on the card): the description shown to agents, and under *Advanced* the precision, chunk size, and how often searches look for changed files (every 5 minutes at most by default).

## Sharing an index

Indexing a whole engine takes time, so a team can share it:

- **⋯ → Export** on an index card saves it as one compressed `.allindex` file.
- **Import** (header) loads someone's export against *your* copy of the source. Every piece of code is checked against your local files: anything missing or different is dropped and re-indexed, so an export can never inject code you don't have. The exporter's description is not imported; add your own under **Settings**, since agents read it.

Exports contain the text of your files. Only share them with people allowed to have it (for Unreal Engine: other licensees, e.g. inside your studio).

## Tips

- **Unreal Engine source:** index `Engine/Source` with the *Unreal Engine 5* preset. Ignore the platforms and RHIs you don't use (e.g. `Android`, `IOS`, `VulkanRHI`), or include only `Source/Runtime`, `Plugins/**/Source` and `Shaders`, and save that as your own preset.
- **Point the agent at the right place:** `search_index` accepts a path filter (e.g. `Runtime/Engine/**`) and file types (e.g. only `.h` for declarations). The AGENTS.md paragraph tells agents about this.
- **Changes you just made:** A search uses the index as it is and updates it in the background, so edits from the last few minutes may only show up in the next search. Results from files that changed since they were indexed are marked.
- **"No matching files found":** the app refuses to wipe an index when its folder suddenly looks empty (unplugged drive, unsynced workspace). Fix the folder, or use **⋯ → Full rebuild** if the files were really removed.
- **Slow first build:** check **GPU** and the chunks/sec in the progress drawer. If you see CPU speeds on a GPU machine, download the provider for your GPU.

## Privacy & security

- Code, documents, indexes and searches stay on your PC. The app only goes online to download AI models (Hugging Face), Windows ML GPU providers (Microsoft) and to check for updates (GitHub).
- It uses your system's certificate store and proxy settings, so it works on corporate networks.
- Updates are signed; the app verifies the signature before installing.
- Data location: `%APPDATA%\all-index` (override with the `ALL_INDEX_HOME` environment variable).

## Uninstall

Uninstall *All-Index* from Windows Settings → Apps. Before that, press **Disconnect** under **Connect agents** for each connected agent. Afterwards, delete `%APPDATA%\all-index` to remove indexes and models.
