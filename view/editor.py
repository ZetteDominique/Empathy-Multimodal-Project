"""Offline Monaco Editor component for NiceGUI with line decorations, focus dimming, and undo tracking."""
from collections.abc import Callable
import json
from pathlib import Path
from nicegui import app, ui

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"
ASSETS_DIR = PROJECT_ROOT / "assets"

_assets_registered = False

MONACO_HEAD_HTML = r"""
<style>
  .empathy-monaco-host {
    width: 100%;
    height: 360px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    overflow: hidden;
    background: #ffffff;
    transition: box-shadow 0.25s ease, border-color 0.25s ease;
  }
  .empathy-monaco-host.focus-active {
    border-color: #60a5fa;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.14);
  }
  .empathy-error-line {
    background-color: rgba(239, 68, 68, 0.16) !important;
    border-left: 3px solid #ef4444 !important;
  }
  .empathy-error-glyph {
    background: #ef4444;
    border-radius: 50%;
    width: 9px !important;
    height: 9px !important;
    margin-left: 6px;
    margin-top: 7px;
  }
  .empathy-focus-band {
    background-color: rgba(59, 130, 246, 0.06) !important;
  }
  .empathy-dim-line {
    opacity: 0.28 !important;
  }
  @keyframes empathyPulse {
    0% { box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.55); }
    70% { box-shadow: 0 0 0 9px rgba(59, 130, 246, 0); }
    100% { box-shadow: 0 0 0 0 rgba(59, 130, 246, 0); }
  }
  .empathy-speaking {
    animation: empathyPulse 1.15s infinite;
  }
</style>
<script>
(function() {
  if (window.EmpathyMonaco) return;
  const instances = {};
  let loadPromise = null;

  function ensureLoaded() {
    if (window.monaco && window.monaco.editor) {
      return Promise.resolve(window.monaco);
    }
    if (loadPromise) return loadPromise;
    loadPromise = new Promise((resolve, reject) => {
      const boot = () => {
        if (typeof window.require !== 'function') {
          reject(new Error('Monaco AMD loader unavailable'));
          return;
        }
        window.require.config({ paths: { vs: '/static/monaco/vs' } });
        window.require(['vs/editor/editor.main'], () => resolve(window.monaco), reject);
      };
      if (document.getElementById('monaco-amd-loader')) {
        boot();
        return;
      }
      const script = document.createElement('script');
      script.id = 'monaco-amd-loader';
      script.src = '/static/monaco/vs/loader.js';
      script.onload = boot;
      script.onerror = (e) => reject(e);
      document.head.appendChild(script);
    });
    return loadPromise;
  }

  function create(containerId, initialCode, prefix) {
    dispose(containerId);
    const host = document.getElementById(containerId);
    if (!host) return;
    ensureLoaded().then((monaco) => {
      const currentHost = document.getElementById(containerId);
      if (!currentHost) return;
      currentHost.innerHTML = '';
      const editor = monaco.editor.create(currentHost, {
        value: initialCode || '',
        language: 'c',
        theme: 'vs',
        automaticLayout: true,
        minimap: { enabled: false },
        fontSize: 14,
        lineHeight: 22,
        scrollBeyondLastLine: false,
        tabSize: 4,
        insertSpaces: true,
        glyphMargin: true,
        lineNumbers: 'on',
        renderLineHighlight: 'line',
        padding: { top: 8, bottom: 8 },
        fontFamily: "'Cascadia Code', 'JetBrains Mono', Consolas, 'Courier New', monospace",
      });

      const state = {
        editor,
        decorations: [],
        suppress: false,
        pendingIns: 0,
        pendingDel: 0,
        lastLine: 1,
        debounceTimer: null,
        blurHandler: null,
        focusHandler: null,
      };
      instances[containerId] = state;

      // Ctrl+Enter / Cmd+Enter runs the code
      editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => {
        emitEvent(prefix + '_run_shortcut', { code: editor.getValue() });
      });

      editor.onDidChangeModelContent((e) => {
        if (state.suppress) return;
        let ins = 0;
        let del = 0;
        for (const ch of e.changes) {
          ins += (ch.text || '').length;
          del += (ch.rangeLength || 0);
        }
        const pos = editor.getPosition();
        const line = pos ? pos.lineNumber : 1;
        state.lastLine = line;

        if (e.isUndoing) {
          emitEvent(prefix + '_undo', { cursor_line: line, deleted: del, inserted: ins, code: editor.getValue() });
          return;
        }
        if (e.isRedoing) {
          emitEvent(prefix + '_redo', { cursor_line: line, code: editor.getValue() });
          return;
        }
        state.pendingIns += ins;
        state.pendingDel += del;
        if (state.debounceTimer) clearTimeout(state.debounceTimer);
        state.debounceTimer = setTimeout(() => {
          const payload = {
            inserted: state.pendingIns,
            deleted: state.pendingDel,
            cursor_line: state.lastLine,
            code: editor.getValue(),
          };
          state.pendingIns = 0;
          state.pendingDel = 0;
          state.debounceTimer = null;
          emitEvent(prefix + '_edit', payload);
        }, 400);
      });

      editor.onDidPaste((e) => {
        const model = editor.getModel();
        let len = 0;
        if (model && e.range) {
          len = model.getValueInRange(e.range).length;
        }
        const pos = editor.getPosition();
        emitEvent(prefix + '_paste', { length: len, cursor_line: pos ? pos.lineNumber : 1 });
      });

      state.blurHandler = () => emitEvent(prefix + '_window_blur', {});
      state.focusHandler = () => emitEvent(prefix + '_window_focus', {});
      window.addEventListener('blur', state.blurHandler);
      window.addEventListener('focus', state.focusHandler);

      emitEvent(prefix + '_ready', {});
    }).catch((err) => {
      console.error('Monaco failed to load:', err);
      const h = document.getElementById(containerId);
      if (h) h.innerText = 'Editor failed to load. Please refresh the page.';
    });
  }

  function setValue(containerId, code) {
    const state = instances[containerId];
    if (!state) return;
    state.suppress = true;
    try {
      state.editor.setValue(code || '');
    } finally {
      state.suppress = false;
    }
  }

  function getValue(containerId) {
    const state = instances[containerId];
    return state ? state.editor.getValue() : null;
  }

  function applyAdaptation(containerId, level, targetLine, markerText) {
    const state = instances[containerId];
    if (!state || !window.monaco) return;
    const editor = state.editor;
    const model = editor.getModel();
    const host = document.getElementById(containerId);
    if (!model) return;

    const lineCount = model.getLineCount();
    const newDecs = [];
    const markers = [];

    if (level >= 1 && targetLine && targetLine >= 1) {
      const clamped = Math.min(Math.max(1, targetLine), lineCount);
      newDecs.push({
        range: new window.monaco.Range(clamped, 1, clamped, 1),
        options: {
          isWholeLine: true,
          className: 'empathy-error-line',
          glyphMarginClassName: 'empathy-error-glyph',
          overviewRuler: { color: '#ef4444', position: window.monaco.editor.OverviewRulerLane.Full },
        },
      });
      editor.revealLineInCenterIfOutsideViewport(clamped);

      // Severity >= 2: inline error squiggle & hover tooltip on the broken line (reduces split-attention load)
      if (level >= 2 && markerText) {
        const lineText = model.getLineContent(clamped) || '';
        const firstNonWs = lineText.search(/\S/);
        const startCol = firstNonWs >= 0 ? firstNonWs + 1 : 1;
        const endCol = Math.max(startCol + 1, lineText.length + 1);
        markers.push({
          severity: window.monaco.MarkerSeverity.Error,
          startLineNumber: clamped,
          startColumn: startCol,
          endLineNumber: clamped,
          endColumn: endCol,
          message: markerText,
        });
      }

      if (level >= 3) {
        const bandStart = Math.max(1, clamped - 3);
        const bandEnd = Math.min(lineCount, clamped + 3);
        for (let ln = 1; ln <= lineCount; ln++) {
          if (ln === clamped) continue;
          if (ln >= bandStart && ln <= bandEnd) {
            newDecs.push({
              range: new window.monaco.Range(ln, 1, ln, 1),
              options: { isWholeLine: true, className: 'empathy-focus-band' },
            });
          } else {
            newDecs.push({
              range: new window.monaco.Range(ln, 1, ln, 1),
              options: { isWholeLine: true, inlineClassName: 'empathy-dim-line' },
            });
          }
        }
      }
    }

    state.decorations = editor.deltaDecorations(state.decorations, newDecs);
    window.monaco.editor.setModelMarkers(model, 'empathy', markers);
    if (level >= 3) {
      editor.updateOptions({ fontSize: 15, lineHeight: 25 });
      if (host) host.classList.add('focus-active');
    } else {
      editor.updateOptions({ fontSize: 14, lineHeight: 22 });
      if (host) host.classList.remove('focus-active');
    }
  }

  function dispose(containerId) {
    const state = instances[containerId];
    if (!state) return;
    if (state.debounceTimer) clearTimeout(state.debounceTimer);
    if (state.blurHandler) window.removeEventListener('blur', state.blurHandler);
    if (state.focusHandler) window.removeEventListener('focus', state.focusHandler);
    try { state.editor.dispose(); } catch (_) {}
    delete instances[containerId];
  }

  window.EmpathyMonaco = { create, setValue, getValue, applyAdaptation, dispose };

  window.EmpathyTTS = (() => {
    let activeAudio = null;
    let activeAvatarId = null;
    let pendingPlay = null;

    function setPulse(avatarId, on) {
      if (!avatarId) return;
      const el = document.getElementById(avatarId);
      if (!el) return;
      if (on) el.classList.add('empathy-speaking');
      else el.classList.remove('empathy-speaking');
    }

    function stop() {
      pendingPlay = null;
      if (activeAudio) {
        try { activeAudio.pause(); activeAudio.currentTime = 0; } catch (_) {}
        activeAudio = null;
      }
      if ('speechSynthesis' in window) {
        try { window.speechSynthesis.cancel(); } catch (_) {}
      }
      if (activeAvatarId) {
        setPulse(activeAvatarId, false);
        activeAvatarId = null;
      }
    }

    function speakFallbackFemale(text, avatarId) {
      if (!text || !('speechSynthesis' in window)) return;
      try {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.rate = 1.0;
        u.pitch = 1.08;
        const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
        const femaleRe = /(Ava|Aria|Jenny|Rosa|Michelle|Ana|Zira|Samantha|Victoria|Karen|Tessa|Fiona|Female|Google US English)/i;
        const maleRe = /(David|Mark|George|Daniel|Alex|Guy|Ryan|Andrew|Brian|Male)/i;
        const preferred = voices.find(v => /en/i.test(v.lang) && femaleRe.test(v.name) && !maleRe.test(v.name))
          || voices.find(v => /en/i.test(v.lang) && !maleRe.test(v.name));
        if (preferred) u.voice = preferred;
        activeAvatarId = avatarId || null;
        u.onstart = () => setPulse(avatarId, true);
        u.onend = () => setPulse(avatarId, false);
        u.onerror = () => setPulse(avatarId, false);
        window.speechSynthesis.speak(u);
      } catch (e) {
        console.warn('Fallback TTS unavailable:', e);
      }
    }

    function playUrl(url, fallbackText, avatarId) {
      stop();
      if (!url) {
        speakFallbackFemale(fallbackText, avatarId);
        return;
      }
      const audio = new Audio(url);
      activeAudio = audio;
      activeAvatarId = avatarId || null;
      audio.onplay = () => setPulse(avatarId, true);
      audio.onended = () => { setPulse(avatarId, false); activeAudio = null; };
      audio.onerror = () => {
        setPulse(avatarId, false);
        activeAudio = null;
        speakFallbackFemale(fallbackText, avatarId);
      };
      audio.play().catch((err) => {
        setPulse(avatarId, false);
        activeAudio = null;
        if (err && err.name === 'NotAllowedError') {
          // Browser blocked autoplay before first click; play immediately on next user interaction
          pendingPlay = { url, fallbackText, avatarId };
        } else {
          speakFallbackFemale(fallbackText, avatarId);
        }
      });
    }

    // Unlock queued audio on first user click/keydown if autoplay was blocked
    const unlock = () => {
      if (!pendingPlay) return;
      const p = pendingPlay;
      pendingPlay = null;
      playUrl(p.url, p.fallbackText, p.avatarId);
    };
    window.addEventListener('pointerdown', unlock, true);
    window.addEventListener('keydown', unlock, true);

    return { playUrl, speak: speakFallbackFemale, stop };
  })();
})();
</script>
"""


def register_monaco_assets() -> None:
    global _assets_registered
    if _assets_registered:
        return
    if STATIC_DIR.exists():
        app.add_static_files("/static", STATIC_DIR)
    if ASSETS_DIR.exists():
        app.add_static_files("/assets", ASSETS_DIR)
    ui.add_head_html(MONACO_HEAD_HTML + '\n<script src="/static/client_sensors.js"></script>', shared=True)
    _assets_registered = True


def _unpack_args(args) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, list) and args and isinstance(args[0], dict):
        return args[0]
    return {}


class MonacoEditor:
    """Thin Python wrapper around window.EmpathyMonaco for one task view."""

    def __init__(
        self,
        container_id: str,
        initial_code: str,
        on_edit: Callable[[dict], None],
        on_undo: Callable[[dict], None],
        on_redo: Callable[[dict], None],
        on_paste: Callable[[dict], None],
        on_blur: Callable[[], None],
        on_focus: Callable[[], None],
        on_run_shortcut: Callable[[str], None],
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        self.container_id = container_id
        self.prefix = f"mon_{container_id}"
        self.value = initial_code

        self.host = ui.element("div").props(f'id="{container_id}"').classes("empathy-monaco-host")

        ui.on(f"{self.prefix}_edit", lambda e: self._handle_edit(_unpack_args(e.args), on_edit))
        ui.on(f"{self.prefix}_undo", lambda e: self._handle_undo(_unpack_args(e.args), on_undo))
        ui.on(f"{self.prefix}_redo", lambda e: self._handle_redo(_unpack_args(e.args), on_redo))
        ui.on(f"{self.prefix}_paste", lambda e: on_paste(_unpack_args(e.args)))
        ui.on(f"{self.prefix}_window_blur", lambda _: on_blur())
        ui.on(f"{self.prefix}_window_focus", lambda _: on_focus())
        ui.on(
            f"{self.prefix}_run_shortcut",
            lambda e: self._handle_run_shortcut(_unpack_args(e.args), on_run_shortcut),
        )
        if on_ready is not None:
            ui.on(f"{self.prefix}_ready", lambda _: on_ready())

        # Mount editor right after DOM element is painted
        ui.timer(
            0.05,
            lambda: ui.run_javascript(
                f"window.EmpathyMonaco && window.EmpathyMonaco.create("
                f"{json.dumps(self.container_id)}, {json.dumps(self.value)}, {json.dumps(self.prefix)});"
            ),
            once=True,
        )

    def _handle_edit(self, data: dict, cb: Callable[[dict], None]) -> None:
        if "code" in data:
            self.value = data["code"]
        cb(data)

    def _handle_undo(self, data: dict, cb: Callable[[dict], None]) -> None:
        if "code" in data:
            self.value = data["code"]
        cb(data)

    def _handle_redo(self, data: dict, cb: Callable[[dict], None]) -> None:
        if "code" in data:
            self.value = data["code"]
        cb(data)

    def _handle_run_shortcut(self, data: dict, cb: Callable[[str], None]) -> None:
        if "code" in data:
            self.value = data["code"]
        cb(self.value)

    async def get_code(self) -> str:
        try:
            code = await ui.run_javascript(
                f"window.EmpathyMonaco ? window.EmpathyMonaco.getValue({json.dumps(self.container_id)}) : null",
                timeout=2.0,
            )
            if isinstance(code, str):
                self.value = code
        except Exception:
            pass
        return self.value

    def set_code(self, code: str) -> None:
        self.value = code
        ui.run_javascript(
            f"window.EmpathyMonaco && window.EmpathyMonaco.setValue("
            f"{json.dumps(self.container_id)}, {json.dumps(code)});"
        )

    def apply_adaptation(self, level: int, target_line: int | None, marker_text: str | None = None) -> None:
        ui.run_javascript(
            f"window.EmpathyMonaco && window.EmpathyMonaco.applyAdaptation("
            f"{json.dumps(self.container_id)}, {int(level)}, {json.dumps(target_line)}, {json.dumps(marker_text)});"
        )

    def dispose(self) -> None:
        ui.run_javascript(
            f"window.EmpathyMonaco && window.EmpathyMonaco.dispose({json.dumps(self.container_id)});"
        )
