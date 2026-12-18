/* Portfolio assistant: a small retrieval chatbot that answers only from assets/chat-kb.js.
   Runs entirely in the browser — no API calls, nothing leaves the page. */
(function () {
  var script = document.currentScript;
  var ROOT = new URL('../', script.src).href;

  var CSS = [
    '.hcb-launch{position:fixed;right:24px;bottom:24px;z-index:1000;display:grid;place-items:center;width:56px;height:56px;padding:0;border:0;border-radius:50%;background:#7a1d26;color:#fff;font:600 14.5px "IBM Plex Sans",system-ui,sans-serif;cursor:pointer;box-shadow:0 10px 28px -10px rgba(122,29,38,.65),0 2px 6px rgba(22,24,29,.12);transition:transform .25s cubic-bezier(.2,.7,.2,1),background .2s,box-shadow .25s}',
    '.hcb-launch:hover{background:#94262f;transform:translateY(-2px);box-shadow:0 14px 32px -10px rgba(122,29,38,.7),0 2px 6px rgba(22,24,29,.12)}',
    '.hcb-launch:focus-visible{outline:3px solid #f4ebe9;outline-offset:2px}',
    '.hcb-launch svg{width:26px;height:26px}',
    '.hcb-panel{position:fixed;right:24px;bottom:92px;z-index:1000;width:340px;height:min(500px,calc(100vh - 124px));display:flex;flex-direction:column;background:#fff;border:1px solid #e2ddd3;border-radius:16px;box-shadow:0 30px 70px -24px rgba(22,24,29,.35),0 4px 12px rgba(22,24,29,.06);overflow:hidden;font-family:"IBM Plex Sans",system-ui,sans-serif;color:#16181d;transform-origin:bottom right;animation:hcb-in .28s cubic-bezier(.2,.7,.2,1)}',
    '.hcb-panel[hidden]{display:none}',
    '@keyframes hcb-in{from{opacity:0;transform:translateY(12px) scale(.97)}to{opacity:1;transform:none}}',
    '.hcb-head{display:flex;align-items:center;gap:10px;padding:12px 12px 12px 14px;border-bottom:1px solid #e2ddd3;background:#fff}',
    '.hcb-av{width:32px;height:32px;border-radius:8px;background:#7a1d26;color:#fff;display:grid;place-items:center;font:600 13px "IBM Plex Mono",monospace;flex:none}',
    '.hcb-head b{display:block;font-size:14px;letter-spacing:-.01em}',
    '.hcb-head small{display:flex;align-items:center;gap:6px;font-size:12px;color:#6b6e76}',
    '.hcb-head small i{width:7px;height:7px;border-radius:50%;background:#2f6b4f}',
    '.hcb-x{margin-left:auto;width:34px;height:34px;border:0;border-radius:8px;background:transparent;color:#3d4048;cursor:pointer;display:grid;place-items:center}',
    '.hcb-x:hover{background:#f4f1eb}',
    '.hcb-x:focus-visible,.hcb-chip:focus-visible,.hcb-send:focus-visible,.hcb-in:focus-visible{outline:2px solid #7a1d26;outline-offset:2px}',
    '.hcb-log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px;background:#faf9f6;scroll-behavior:smooth}',
    '.hcb-msg{max-width:90%;padding:9px 12px;border-radius:12px;font-size:13.5px;line-height:1.55;overflow-wrap:anywhere}',
    '.hcb-bot{align-self:flex-start;background:#fff;border:1px solid #e2ddd3;border-top-left-radius:4px;color:#22252b}',
    '.hcb-user{align-self:flex-end;background:#7a1d26;color:#fff;border-top-right-radius:4px}',
    '.hcb-bot a{color:#7a1d26;font-weight:500;cursor:pointer}',
    '.hcb-bot .hcb-more{display:inline-block;margin-top:8px;font:500 12.5px "IBM Plex Mono",monospace;text-decoration:none}',
    '.hcb-bot .hcb-more:hover{text-decoration:underline}',
    '.hcb-typing{display:inline-flex;gap:4px;padding:13px 14px}',
    '.hcb-caret{display:inline-block;width:7px;height:1.05em;margin-left:2px;vertical-align:-3px;background:#7a1d26;border-radius:1px;animation:hcb-blink .9s steps(2,start) infinite}',
    '@keyframes hcb-blink{to{visibility:hidden}}',
    '.hcb-typing i{width:6px;height:6px;border-radius:50%;background:#b9b2a6;animation:hcb-b 1s infinite}',
    '.hcb-typing i:nth-child(2){animation-delay:.15s}.hcb-typing i:nth-child(3){animation-delay:.3s}',
    '@keyframes hcb-b{0%,80%,100%{opacity:.35;transform:none}40%{opacity:1;transform:translateY(-3px)}}',
    '.hcb-sugg[hidden]{display:none}',
    '.hcb-sugg{display:flex;flex-wrap:wrap;gap:6px;padding:10px 14px 0;background:#fff;border-top:1px solid #e2ddd3}',
    '.hcb-chip{font:500 12.5px "IBM Plex Sans",system-ui,sans-serif;color:#3d4048;background:#fff;border:1px solid #cfc9bd;border-radius:999px;padding:5px 11px;cursor:pointer;transition:border-color .15s,color .15s,background .15s}',
    '.hcb-chip:hover{border-color:#7a1d26;color:#7a1d26;background:#fbf7f6}',
    '.hcb-form{display:flex;gap:8px;padding:10px 14px 8px;background:#fff}',
    '.hcb-in{flex:1;min-width:0;height:42px;border:1px solid #cfc9bd;border-radius:10px;padding:0 12px;font:400 14.5px "IBM Plex Sans",system-ui,sans-serif;color:#16181d;background:#fff}',
    '.hcb-in:focus{border-color:#7a1d26;outline:none}',
    '.hcb-send{width:42px;height:42px;border:0;border-radius:10px;background:#7a1d26;color:#fff;cursor:pointer;display:grid;place-items:center;flex:none}',
    '.hcb-send:hover{background:#94262f}',
    '.hcb-send:disabled{background:#cfc9bd;cursor:default}',
    '.hcb-foot{padding:0 14px 10px;font:400 11px "IBM Plex Mono",monospace;color:#8a8d94;background:#fff}',
    '@media (max-width:600px){',
    '.hcb-launch{right:16px;bottom:16px}',
    '.hcb-panel{left:0;right:0;bottom:0;width:auto;height:min(72vh,520px);border-radius:16px 16px 0 0;border-bottom:0}',
    '.hcb-open .hcb-launch{display:none}',
    '}',
    '@media (prefers-reduced-motion:reduce){.hcb-panel{animation:none}.hcb-launch{transition:none}.hcb-typing i{animation:none}.hcb-log{scroll-behavior:auto}}'
  ].join('\n');

  var ICON_CHAT = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12Z"/><path d="M8.5 12h.01M12 12h.01M15.5 12h.01" stroke-width="2.6"/></svg>';
  var ICON_X = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';
  var ICON_SEND = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>';

  /* ---------------- retrieval ---------------- */
  var STOP = ('a an the is are was were be been being do does did of to in on for with at by from and or but if it its it\'s this that these those ' +
    'i me my you your she her hers he his they them their we our can could would should will shall may might what which who whom whose ' +
    'how why when where there here about tell show give me please any some much many more most than then so very just also into over ' +
    'has have had get got as up out not no yes')
    .split(' ').reduce(function (o, w) { o[w] = 1; return o; }, {});

  function stem(w) {
    if (w.length > 5 && /ing$/.test(w)) return w.slice(0, -3);
    if (w.length > 4 && /ed$/.test(w)) return w.slice(0, -2);
    if (w.length > 3 && /s$/.test(w) && !/ss$/.test(w)) return w.slice(0, -1);
    return w;
  }
  function tokens(s) {
    return (s.toLowerCase().match(/[a-z0-9&]+/g) || [])
      .filter(function (w) { return !STOP[w] && w.length > 1; })
      .map(stem);
  }
  function overlap(q, entryTokens) {
    var n = 0;
    q.forEach(function (w) { if (entryTokens[w]) n++; });
    return n;
  }

  var KB, ctx = null, VOCAB = {}, OWNERS = {};
  var GENERIC = 'see work does make use used it one thing part bit kind sort else again explain detail details more good bad big small well'
    .split(' ').reduce(function (o, w) { o[stem(w)] = 1; return o; }, {});

  function prepare() {
    KB.entries.forEach(function (e) {
      e.tok = {};
      tokens((e.k || '') + ' ' + (e.t || '')).forEach(function (w) {
        e.tok[w] = 1; VOCAB[w] = 1;
        if (e.p) { (OWNERS[w] = OWNERS[w] || {})[e.p] = 1; }
      });
    });
  }
  // A word is "known" if the knowledge base or a topic pattern recognises it.
  function known(w) {
    if (VOCAB[w] || GENERIC[w]) return true;
    var padded = ' ' + w + ' ';
    return Object.keys(KB.topics).some(function (t) { return KB.topics[t].test(padded); });
  }

  function detectProject(ql) {
    var best = null, bestN = 0;
    Object.keys(KB.projects).forEach(function (id) {
      var re = new RegExp(KB.projects[id].re.source, 'g');
      var n = (ql.match(re) || []).length;
      if (n > bestN) { bestN = n; best = id; }
    });
    return best;
  }

  function answer(q) {
    var ql = ' ' + q.toLowerCase().trim() + ' ';
    var qt = tokens(q);
    var topics = {};
    Object.keys(KB.topics).forEach(function (t) { if (KB.topics[t].test(ql)) topics[t] = 1; });
    var nTopics = Object.keys(topics).length;

    var general = KB.entries.filter(function (e) { return !e.p && e.re && e.re.test(ql.trim()); });
    var P = detectProject(ql);
    if (!P) {
      // A keyword that only one project uses ("tuned", "fifo", "pdf") names that project.
      var owners = {};
      qt.forEach(function (w) {
        var o = OWNERS[w] ? Object.keys(OWNERS[w]) : [];
        if (o.length === 1) owners[o[0]] = (owners[o[0]] || 0) + 1;
      });
      var ids = Object.keys(owners);
      if (ids.length === 1 && general.length === 0) P = ids[0];
    }
    var usedCtx = false;
    if (!P && ctx && (general.length === 0 || general.every(function (g) { return g.t === 'demo'; }))) {
      // Follow-up questions ("Does it make money?") reuse the last project, but only if they
      // actually connect to it through a topic or a keyword — otherwise say "I don't know".
      var ctxOverlap = KB.entries.some(function (e) { return e.p === ctx && overlap(qt, e.tok) > 0; });
      var allKnown = qt.every(known);
      var related = ctxOverlap || (nTopics > 0 && allKnown);
      if (related) { P = ctx; usedCtx = true; }
    }

    var candidates = [];
    if (P) {
      var mine = KB.entries.filter(function (e) { return e.p === P; });
      var ov = mine.map(function (e) { return overlap(qt, e.tok); });
      var anyOverlap = ov.some(function (n) { return n > 0; });
      mine.forEach(function (e, i) {
        var s = 5 + (topics[e.t] ? 3 : 0) + ov[i] * 3;
        if (e.t === 'summary' && !anyOverlap && nTopics === 0) s += 2;
        if (e.t === 'summary' && !usedCtx && nTopics === 0) s += 1;
        candidates.push({ e: e, s: s, o: ov[i] });
      });
    } else {
      KB.entries.forEach(function (e) {
        if (e.p) {
          var o = overlap(qt, e.tok);
          // A keyword that belongs to only one project (e.g. "pdf", "fifo") is enough on its own.
          var distinct = qt.some(function (w) { return e.tok[w] && OWNERS[w] && Object.keys(OWNERS[w]).length === 1 && e.t !== 'summary'; });
          if (o >= 2) candidates.push({ e: e, s: o * 1.5, o: o });
          else if (o === 1 && distinct) candidates.push({ e: e, s: 4.5, o: 1 });
        }
      });
    }
    general.forEach(function (g) {
      var s = g.t === 'personal' ? 12 : 6;
      if (P && !usedCtx && /^(list|skills|best|demo|approach|about)$/.test(g.t)) s -= 3;
      candidates.push({ e: g, s: s, o: 0 });
    });

    candidates.sort(function (a, b) { return (b.s - a.s) || (b.o - a.o); });
    var top = candidates[0];
    if (!top || top.s < 4) return null;
    if (top.e.p) ctx = top.e.p;
    return top.e;
  }

  /* ---------------- rendering ---------------- */
  function html(e) {
    var h = e.a.replace(/\{root\}/g, ROOT).replace(/<a data-p="(\w+)">/g, function (_, id) {
      return '<a href="' + ROOT + KB.projects[id].url + '">';
    });
    if (e.p) {
      h += '<br><a class="hcb-more" href="' + ROOT + KB.projects[e.p].url + '">Read the ' + KB.projects[e.p].name + ' case study →</a>';
    }
    return h;
  }

  var FALLBACK = 'I couldn\'t find that in Hyerin\'s portfolio — I only answer from the case studies on this site. ' +
    'Try one of the suggestions, or ask Hyerin directly at <a href="mailto:hyerinchung98@gmail.com">hyerinchung98@gmail.com</a>.';
  var KO = 'I answer in English, based on the English case studies. Try a question like "What projects has Hyerin built?" ' +
    '(영어로 질문해 주세요 — 예: "What projects has Hyerin built?")';
  var WELCOME = 'Hi! I\'m Hyerin\'s portfolio assistant. Ask me about her projects — methods, results, tools or demos.';

  var el = {}, history = [], busy = false;
  var STORE = 'hcb-history-v1';

  function save() {
    try { sessionStorage.setItem(STORE, JSON.stringify({ h: history.slice(-30), ctx: ctx })); } catch (e) {}
  }
  function load() {
    try {
      var d = JSON.parse(sessionStorage.getItem(STORE) || 'null');
      if (d && d.h) { history = d.h; ctx = d.ctx || null; }
    } catch (e) {}
  }

  function addMsg(role, content, isHtml, skipStore) {
    var m = document.createElement('div');
    m.className = 'hcb-msg ' + (role === 'user' ? 'hcb-user' : 'hcb-bot');
    if (isHtml) m.innerHTML = content; else m.textContent = content;
    el.log.appendChild(m);
    el.log.scrollTop = el.log.scrollHeight;
    if (!skipStore) { history.push({ r: role, c: content, h: !!isHtml }); save(); }
    return m;
  }

  function setSuggestions(list) {
    el.sugg.innerHTML = '';
    list.slice(0, 4).forEach(function (s) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'hcb-chip'; b.textContent = s;
      b.addEventListener('click', function () { ask(s); });
      el.sugg.appendChild(b);
    });
    el.sugg.hidden = list.length === 0;
  }

  var REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Reveal an HTML answer a few characters at a time. Tags are emitted as soon as they are
  // reached, entities count as one character, and a caret marks the writing position.
  function stream(m, full, done) {
    if (REDUCED) { m.innerHTML = full; done(); return; }
    var units = [];
    full.split(/(<[^>]+>)/).forEach(function (part) {
      if (!part) return;
      if (part.charAt(0) === '<') units.push({ s: part, tag: true });
      else (part.match(/&[#\w]+;|[\s\S]/g) || []).forEach(function (c) { units.push({ s: c }); });
    });
    var textCount = units.filter(function (u) { return !u.tag; }).length;
    var step = Math.max(2, Math.ceil(textCount / 140));
    var i = 0, out = '';
    el.log.setAttribute('aria-busy', 'true');
    (function tick() {
      var stick = el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight < 48;
      var n = 0;
      while (i < units.length && (n < step || units[i].tag)) {
        if (!units[i].tag) n++;
        out += units[i].s; i++;
      }
      if (i < units.length) {
        m.innerHTML = out + '<span class="hcb-caret" aria-hidden="true"></span>';
        if (stick) el.log.scrollTop = el.log.scrollHeight;
        setTimeout(tick, 18);
      } else {
        m.innerHTML = full;
        if (stick) el.log.scrollTop = el.log.scrollHeight;
        el.log.removeAttribute('aria-busy');
        done();
      }
    })();
  }

  function reply(content, suggestions) {
    var m = document.createElement('div');
    m.className = 'hcb-msg hcb-bot';
    el.log.appendChild(m);
    el.log.scrollTop = el.log.scrollHeight;
    history.push({ r: 'bot', c: content, h: true }); save();
    el.sugg.hidden = true;
    stream(m, content, function () {
      setSuggestions(suggestions);
      busy = false;
      el.send.disabled = !el.input.value.trim();
    });
  }

  function ask(q) {
    q = (q || '').trim();
    if (!q || busy) return;
    busy = true;
    el.input.value = ''; el.send.disabled = true;
    addMsg('user', q, false);
    var typing = document.createElement('div');
    typing.className = 'hcb-msg hcb-bot hcb-typing';
    typing.innerHTML = '<i></i><i></i><i></i>';
    typing.setAttribute('aria-label', 'Typing');
    el.log.appendChild(typing);
    el.log.scrollTop = el.log.scrollHeight;

    var e = /[\u3131-\uD79D]/.test(q) && !/^(안녕)/.test(q.trim()) ? 'ko' : answer(q);
    setTimeout(function () {
      typing.remove();
      if (e === 'ko') reply(KO, KB.suggestions.start);
      else if (!e) reply(FALLBACK, KB.suggestions.start);
      else {
        var next = e.p ? KB.suggestions[e.p] : KB.suggestions.start;
        reply(html(e), next.filter(function (s) { return s.toLowerCase() !== q.toLowerCase(); }));
      }
    }, REDUCED ? 0 : 420);
  }

  function open() {
    el.panel.hidden = false;
    el.launch.setAttribute('aria-expanded', 'true');
    document.documentElement.classList.add('hcb-open');
    setTimeout(function () { el.input.focus(); }, 50);
    el.log.scrollTop = el.log.scrollHeight;
  }
  function close() {
    el.panel.hidden = true;
    el.launch.setAttribute('aria-expanded', 'false');
    document.documentElement.classList.remove('hcb-open');
    el.launch.focus();
  }

  function build() {
    var style = document.createElement('style');
    style.textContent = CSS;
    document.head.appendChild(style);

    el.launch = document.createElement('button');
    el.launch.type = 'button';
    el.launch.className = 'hcb-launch';
    el.launch.setAttribute('aria-expanded', 'false');
    el.launch.setAttribute('aria-controls', 'hcb-panel');
    el.launch.setAttribute('aria-label', 'Ask about Hyerin\'s projects');
    el.launch.innerHTML = ICON_CHAT;
    el.launch.title = 'Ask about my projects';

    el.panel = document.createElement('section');
    el.panel.className = 'hcb-panel';
    el.panel.id = 'hcb-panel';
    el.panel.hidden = true;
    el.panel.setAttribute('role', 'dialog');
    el.panel.setAttribute('aria-label', 'Portfolio assistant');
    el.panel.innerHTML =
      '<div class="hcb-head"><span class="hcb-av" aria-hidden="true">HC</span>' +
      '<div><b>Ask about Hyerin\'s projects</b><small><i></i>Answers from this portfolio only</small></div>' +
      '<button type="button" class="hcb-x" aria-label="Close chat">' + ICON_X + '</button></div>' +
      '<div class="hcb-log" role="log" aria-live="polite"></div>' +
      '<div class="hcb-sugg" aria-label="Suggested questions"></div>' +
      '<form class="hcb-form"><label class="hcb-sr" for="hcb-in" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)">Your question</label>' +
      '<input id="hcb-in" class="hcb-in" type="text" autocomplete="off" maxlength="300" placeholder="Ask about a project…">' +
      '<button type="submit" class="hcb-send" aria-label="Send" disabled>' + ICON_SEND + '</button></form>' +
      '<div class="hcb-foot">Runs in your browser · nothing is sent anywhere</div>';

    document.body.appendChild(el.panel);
    document.body.appendChild(el.launch);
    el.log = el.panel.querySelector('.hcb-log');
    el.sugg = el.panel.querySelector('.hcb-sugg');
    el.input = el.panel.querySelector('.hcb-in');
    el.send = el.panel.querySelector('.hcb-send');

    el.launch.addEventListener('click', function () { el.panel.hidden ? open() : close(); });
    el.panel.querySelector('.hcb-x').addEventListener('click', close);
    el.panel.querySelector('.hcb-form').addEventListener('submit', function (ev) { ev.preventDefault(); ask(el.input.value); });
    el.input.addEventListener('input', function () { el.send.disabled = busy || !el.input.value.trim(); });
    document.addEventListener('keydown', function (ev) { if (ev.key === 'Escape' && !el.panel.hidden) close(); });

    load();
    // On a case-study page, that page's project is the default context for follow-ups.
    if (!ctx) {
      var here = location.pathname.split('/').pop();
      Object.keys(KB.projects).forEach(function (id) {
        if (here && KB.projects[id].url.split('/').pop() === here) ctx = id;
      });
    }
    if (history.length) {
      history.forEach(function (m) { addMsg(m.r, m.c, m.h, true); });
      setSuggestions(ctx ? KB.suggestions[ctx] : KB.suggestions.start);
    } else {
      addMsg('bot', WELCOME, false, true);
      setSuggestions(ctx ? KB.suggestions[ctx].concat(KB.suggestions.start).slice(0, 4) : KB.suggestions.start);
    }
  }

  function init() {
    KB = window.HC_KB;
    if (!KB) return;
    prepare();
    build();
  }

  var kb = document.createElement('script');
  kb.src = ROOT + 'assets/chat-kb.js';
  kb.onload = function () {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
  };
  document.head.appendChild(kb);
})();
