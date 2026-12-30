# Changelog

What changed for users in each version. The section of a version becomes its GitHub release notes, so every version needs one.

## 0.4.5 - 2026-12-30

### Fixed
- Batches could stop growing too early on fast GPUs, because the time a batch waited for the other copy of the model was counted too.

### New
- **Faster model loading with NVIDIA's TensorRT provider:** the version of the model prepared for your GPU is saved, so only the first load after a download or a provider update has to prepare it. It takes about as much disk space as the model.
- The result of a build also shows the batch size it ended with, for example *batches up to 2 × 49k tokens*.

## 0.4.4 - 2026-12-30

### New
- **Indexing makes room for other programs:** All-Index checks the free video memory before every batch and uses up to 75% of it for batches. If a program such as the Unreal editor needs more while you index, batches shrink and All-Index gives memory back.
- With the model included, All-Index uses at most 80% of the GPU's memory (was 65%). If the use can't be measured, it stays at 65%.
- The safety margin for batches is now measured on your GPU instead of assumed, so batches can be larger where there is room.
- The progress panel shows how much GPU memory All-Index uses, how much it allows itself, and what other programs use.
- **Better use of fast GPUs:** batches grow as long as that makes your GPU faster, text is prepared before the GPU needs it, and batches are filled up instead of being cut into a large and a small one.
- **Indexing starts sooner:** the second copy of the model loads while the first one already works, and small updates don't load it at all.
- **Less disk work before embedding:** a full build reads every file once instead of up to three times. Reading and chunking no longer wait for each other, and all CPU cores stay busy until the end.

## 0.4.2 - 2026-12-30

### New
- **See which precision a model runs in:** the model lists show the version used on your PC and its real download size, for example *FP16 1.13 GB*. INT8 can't be chosen for models without it.
- While indexing, the app shows what is running, for example *bge-m3 · FP16 · GPU*, and warns if a model had to fall back to a slower version.

### Fixed
- **Indexing with bge-m3 could fill the video memory and freeze or crash the PC**, even with 16 GB. Batches and the number of model copies now depend on your GPU's memory and the model, and text with unusually many tokens (tables, number lists, generated code) is split into smaller batches.
- All-Index aims to use at most 65% of the GPU's memory while indexing.
- **Half the GPU memory for more models:** bge-m3, the multilingual-e5 models, nomic-embed-text-v1, jina-v2-base-en, all-MiniLM-L6 and both bge rerankers now run in FP16 on the GPU. Results are the same and existing indexes stay valid. The next build downloads the smaller file once (1.1 GB for bge-m3).
- Building an index with the CLIP text model no longer crashes.
- **INT8 had no effect** for bge-m3, multilingual-e5, jina-v2-base-en, all-MiniLM-L6 and embeddinggemma. It works now; INT8 indexes with these models ask for a rebuild and stay searchable until then.

## 0.4.0 - 2026-12-28

**Local Code RAG is now All-Index**: it indexes documents as well as code.

> All-Index installs as a new app with its own data folder. Add your indexes and connect your agents again. In *Local Code RAG*, press **Disconnect** for each agent before you uninstall it; it doesn't update to All-Index by itself. Exported `.lcrag` files can't be imported; export them again as `.allindex`.

### New
- **Documents:** PDF, Word, PowerPoint, Excel and HTML files can be indexed and searched. Results name the page, slide, sheet or heading.
- **Any language:** two multilingual models, *bge-m3* and *multilingual-e5-small*. You can ask in one language and find text in another. Documents have their own default model in the setup and in **Settings**.
- **Add index** asks what is in the folder (source code, documents or both) and picks file types, ignored folders and model to match.
- **Your own presets:** *Save current…* in the index dialog keeps the file types, included and ignored folders as a button for the next index.
- Markdown is split at its headings, and results show the headings above the text.
- After a build the app says how many files had no usable text (scanned, password protected or binary) or were only partly readable.
- PDF and Office files are read in a separate process with limited memory and time, so a damaged or malicious file can't crash the app or your agent's search.
- HTML is searched as source code in *Source code* indexes and as text in document indexes; you can change this per index.

### Changed
- **Faster start:** the model downloads and loads while your files are scanned and split, not after. The app's search window loads it as soon as you open it.
- One row of presets sets file types and folders together: all code (the new default), C/C++, C#, Java/Kotlin, Python, Rust, web, Unreal Engine 5 and documents. They replace the separate Unreal presets.
- The search tool for agents is called `all-index` (`allindexmcp.exe`, was `rag-mcp.exe`), the data folder `%APPDATA%\all-index` and the environment variables start with `ALL_INDEX_`. Copy the AGENTS.md text into your projects again.

### Fixed
- Text files in UTF-16 or Windows-1252 are read correctly.

## 0.3.1 - 2026-12-22

### Changed
- Renamed products show their new names under **Connect agents**: *Grok Build* (formerly Cursor) and *Devin Desktop* (formerly Windsurf). Existing connections keep working.
- **JetBrains Air:** connecting now covers all agents that run in Air, not only Junie. If you connected Junie with 0.3.0, press *Update* once.
- *Gemini Code Assist* is only listed when it's still installed, because Google is retiring it. Use Google Antigravity instead.

## 0.3.0 - 2026-12-22

### New
- **Connect agents** replaces *Install to Claude Code*. It finds the coding agents on your PC and connects them with one click: Claude Code, GitHub Copilot, OpenAI Codex, Cursor, Google Antigravity, Gemini Code Assist, OpenCode, JetBrains Junie, Visual Studio, Windsurf / Devin Desktop and Claude Desktop.
- Agents can be disconnected from the app, and ones that still point to an old location can be updated.
- A ready-made configuration for any other tool that supports MCP servers.
- The first-launch setup connects any of these agents.

## 0.2.0 - 2026-12-22

### New
- **Test search** (on each index card, in the header, or Ctrl+F): shows the results Claude gets, with path and file type filters.
- **Add index** counts the matching files and their size while you edit the settings.
- **Model downloads show progress.** The reranker is downloaded after a build, instead of during Claude's first search.
- **Builds keep the PC awake** and run one at a time; others wait as "queued".
- **Closing the app during a build asks first.** A stopped build continues with *Index now*.

### Changed
- **Searches answer right away** and pick up changed files in the background. Very recent edits may only show up in the next search.
- New indexes look for changes at most every 5 minutes (was 24 hours). Existing indexes keep their setting; change it under *Settings → Advanced* on the card.
- Precision, chunk size and cooldown moved under *Advanced*. Full rebuild, Export and Delete moved into the "⋯" menu.
- The app window and the search server no longer wait for GPU setup when starting.
- When too many files changed for a background update, the search server waits before checking again instead of rescanning on every search.
- Saving progress during large builds takes less time.
- `list_indexes` and `search_index` are marked as read-only tools for Claude.
- The AGENTS.md text covers path and file type filters. Copy it into your projects again to get this.

### Fixed
- Results from files edited since indexing show the current line numbers, or are marked as outdated if that code is gone.
- Esc no longer discards what you entered in a dialog without asking.
- The default chunk size now fits the default model.
- Several first searches at once load the model only once.
- A failed import no longer leaves data behind.
- Installing an update waits for running imports, exports and deletions.
- "x min ago" on the cards stays up to date.
- Dialogs work better with the keyboard and screen readers.
- "Run setup again" keeps your current choices.

Restart Claude Code after updating, so it uses the new search server.

## 0.1.5 - 2026-12-22

### Fixed
- **A full rebuild no longer wipes the index** when the source folder or drive isn't available.
- **Interrupted builds** are marked "Incomplete", Claude is told that results are partial, and *Index now* continues where the build stopped.
- Changing the model with *Save only* no longer breaks searches: they use the old index until you rebuild.
- An index with the ID `config` no longer hangs. IDs that differ only in upper/lower case, and names reserved by Windows, are rejected.
- Path filters without matches return no results instead of an error. They also ignore upper/lower case and accept full paths.
- Indexes no longer keep growing after many small updates.
- *Cancel* works while a build waits for another one, and searches no longer show an index as "Indexing".
- Files that can't be read are retried next time instead of being counted as indexed, and errors such as a full disk are reported.
- AMD integrated graphics and Intel Arc cards are recognised correctly.
- The "UE Engine runtime only" preset includes the runtime plugins.

### Security
- The key that signs updates is only available to a separate signing step, and every installer's signature is checked before publishing.
- Importing an index drops the exporter's description, because Claude reads it.
- Claude can no longer start a full rebuild through `reindex_path`.
- Updated libraries with known security issues.

## 0.1.4 - 2026-12-04

### New
- **Include folders:** choose which folders to index instead of only excluding some. Supports patterns such as `Plugins/**/Source`, and *Add folder…* picks one inside the root.
- Presets for Unreal Engine, engine runtime only, Unreal projects and project plugins.
- Changing the folders doesn't need a rebuild; the next update adds or removes files.
- `list_indexes` shows the included folders to Claude.

## 0.1.3 - 2026-11-28

### New
- **Setup on first launch:** detects your CPU, memory and GPU, downloads GPU providers, recommends a model and settings that fit, and connects Claude Code. Run it again from *Settings*.
- New README for users. Build and technical information moved to `DEVELOPERS.md`.

### Fixed
- Updates install while Claude Code is open and still using the search server.
- A failed update download can be retried.
- Downloading GPU providers no longer blocks updates or keeps models loaded.

## 0.1.2 - 2026-11-27

### New
- **Updates inside the app:** a daily check (can be turned off) and *Check now* in *Settings*, with *Install & restart* in a banner. Updates are signed and verified before installing.

### Changed
- Model downloads use the Windows certificate store, so they work on company networks that inspect secure traffic.

Versions before this one can't update themselves: download the installer below.

## 0.1.1 - 2026-11-23

No changes to the app. This release only updates how it is built and published.

## 0.1.0 - 2026-11-23

First release: private, local code search for Claude Code.

### Features
- **Desktop app** to add folders, build indexes, follow progress and connect Claude Code.
- **Search server for Claude Code** with `list_indexes`, `search_index` and `reindex_path`.
- **Search by meaning and by name**, with a reranker for better ordering, path and file type filters, and the enclosing class or function on each result.
- **Incremental updates:** only changed files are processed, and small changes are picked up when Claude searches.
- **GPU support through Windows ML**, with optional providers for NVIDIA, AMD, Intel and Qualcomm. Falls back to DirectML or the CPU.
- **Choice of embedding models**, with Standard or INT8 precision per index.
- **Resource modes** (Auto, Low, Max) to keep laptops responsive while indexing.
- **Export and import** indexes as `.lcrag` files; imported code is checked against your own copy of the source.
- **Presets** for Unreal projects and engine source. `.gitignore` is respected, and licence headers repeated across files are skipped.
- **AGENTS.md text** per index, to paste into your projects.
