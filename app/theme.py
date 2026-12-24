"""MovieRec - Thèmes clair et sombre, animations CSS et effets de souris (JavaScript)."""

PALETTES = {
    "dark": dict(bg="#06070c", surface="#10131c", surface2="#171b27", text="#f2f4fa", muted="#9aa1b5",
                 border="rgba(255,255,255,.09)", shadow="rgba(0,0,0,.6)", glass="rgba(16,19,28,.62)",
                 aurora1="rgba(255,61,113,.30)", aurora2="rgba(124,58,237,.30)", aurora3="rgba(34,211,238,.20)",
                 hero_ov="linear-gradient(90deg,rgba(6,7,12,.97) 0%,rgba(6,7,12,.78) 46%,rgba(6,7,12,.12) 100%)",
                 hero_fade="#06070c", input_bg="#10131c", pop_bg="#171b27", chart_grid="rgba(255,255,255,.08)"),
    "light": dict(bg="#f3f4fa", surface="#ffffff", surface2="#eef0f8", text="#0d1020", muted="#5a6178",
                  border="rgba(15,20,50,.10)", shadow="rgba(40,50,110,.22)", glass="rgba(255,255,255,.72)",
                  aurora1="rgba(255,61,113,.22)", aurora2="rgba(124,58,237,.20)", aurora3="rgba(34,211,238,.22)",
                  hero_ov="linear-gradient(90deg,rgba(243,244,250,.98) 0%,rgba(243,244,250,.82) 46%,rgba(243,244,250,.05) 100%)",
                  hero_fade="#f3f4fa", input_bg="#ffffff", pop_bg="#ffffff", chart_grid="rgba(15,20,50,.10)"),
}

ACCENT = "linear-gradient(120deg,#ff3d71,#8b5cf6 55%,#22d3ee)"


def build_css(mode):
    p = PALETTES[mode]
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&display=swap');
:root{{--bg:{p['bg']};--surface:{p['surface']};--surface2:{p['surface2']};--text:{p['text']};--muted:{p['muted']};
--border:{p['border']};--shadow:{p['shadow']};--glass:{p['glass']};--accent:#ff3d71;--accent-grad:{ACCENT}}}

/* ---------- base : fond, texte, fond animé ---------- */
.stApp{{background:var(--bg);color:var(--text)}}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]{{background:transparent!important}}
[data-testid="stAppViewContainer"],[data-testid="stSidebar"]{{position:relative;z-index:1}}
.stApp::before{{content:"";position:fixed;inset:-20%;z-index:0;pointer-events:none;
  background:radial-gradient(40% 40% at 20% 25%,{p['aurora1']},transparent 70%),
             radial-gradient(38% 38% at 80% 20%,{p['aurora2']},transparent 70%),
             radial-gradient(45% 45% at 60% 85%,{p['aurora3']},transparent 70%);
  filter:blur(40px);animation:aurora 22s ease-in-out infinite alternate}}
@keyframes aurora{{0%{{transform:translate3d(-3%,-2%,0) scale(1)}}50%{{transform:translate3d(3%,3%,0) scale(1.12)}}100%{{transform:translate3d(-2%,4%,0) scale(1.05)}}}}
.stApp,.stApp p,.stApp label,.stApp li,.stApp span,.stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:var(--text)}}
.stApp [data-testid="stCaptionContainer"],.stApp small{{color:var(--muted)}}
.block-container{{padding-top:1.4rem;max-width:1400px}}
[data-testid="stDecoration"],[data-testid="stToolbarActions"],footer{{visibility:hidden}}
h1,h2,h3,.mr-display{{font-family:'Outfit',system-ui,sans-serif;letter-spacing:-.025em}}
iframe[height="0"]{{display:none}}
[data-testid="stElementContainer"]:has(iframe[height="0"]){{display:none}}

/* ---------- widgets Streamlit aux couleurs du thème ---------- */
/* Sélecteurs data-testid : stables d'une version de Streamlit à l'autre */
[data-testid="stTextInput"] div,[data-testid="stSelectbox"] div,[data-testid="stMultiSelect"] div,[data-testid="stNumberInput"] div{{
  background-color:{p['input_bg']}!important}}
[data-testid="stTextInput"] input,[data-testid="stSelectbox"] input,[data-testid="stMultiSelect"] input,[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div,[data-testid="stMultiSelect"] div,[data-testid="stNumberInput"] div{{color:var(--text)!important}}
[data-testid="stSelectbox"] svg,[data-testid="stMultiSelect"] svg,[data-testid="stNumberInput"] svg{{fill:var(--text)!important;color:var(--text)!important}}
[data-testid="stTextInput"] [data-testid="stWidgetLabel"] *,[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] *,
[data-testid="stMultiSelect"] [data-testid="stWidgetLabel"] *,[data-testid="stNumberInput"] [data-testid="stWidgetLabel"] *{{background:transparent!important}}
[data-testid="stTextInput"] input::placeholder,[data-testid="stMultiSelect"] input::placeholder{{color:var(--muted)!important;opacity:1}}
[data-testid="stTextInput"] > div > div,[data-testid="stSelectbox"] > div > div,[data-testid="stMultiSelect"] > div > div,[data-testid="stNumberInput"] > div > div{{
  border-radius:14px!important}}
[data-testid="stTextInput"] > div > div:focus-within{{box-shadow:0 0 0 3px rgba(255,61,113,.35),0 8px 30px rgba(255,61,113,.18);border-color:#ff3d71!important}}
[data-testid="stMultiSelect"] [data-baseweb="tag"],[data-testid="stMultiSelect"] [data-baseweb="tag"] div{{background:var(--accent-grad)!important;color:#fff!important;border-radius:999px!important}}
[role="listbox"],[role="listbox"] *,[data-baseweb="popover"] *,[data-baseweb="menu"] *,.react-aria-Popover,.react-aria-Popover *{{
  background-color:{p['pop_bg']}!important;color:var(--text)!important}}
[role="option"]:hover,[role="option"][aria-selected="true"],[role="option"][data-focused="true"]{{background-color:var(--surface2)!important}}
/* fenêtre de fiche film (rendue hors de .stApp) */
[data-testid="stDialog"] > div{{background:var(--bg)!important;border:1px solid var(--border);border-radius:24px!important;
  box-shadow:0 30px 90px var(--shadow);animation:dialogIn .45s cubic-bezier(.2,.8,.2,1)}}
[data-testid="stDialog"] p,[data-testid="stDialog"] span,[data-testid="stDialog"] h1,[data-testid="stDialog"] h2,[data-testid="stDialog"] h3,
[data-testid="stDialog"] li,[data-testid="stDialog"] label,[data-testid="stDialog"] a{{color:var(--text)}}
[data-testid="stDialog"] [data-testid="stCaptionContainer"] *{{color:var(--muted)}}
[data-testid="stDialog"] button svg{{fill:var(--text);color:var(--text)}}
[data-testid="stExpander"] details{{background:var(--glass);border:1px solid var(--border)!important;border-radius:16px;backdrop-filter:blur(10px)}}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{{color:var(--text)!important}}
.stSlider *,[data-testid="stWidgetLabel"] *{{color:var(--text)!important}}
[data-testid="stSlider"] [role="slider"]{{background:#ff3d71!important}}
div[data-testid="stAlert"],[data-testid="stAlertContainer"]{{background:var(--glass)!important;border:1px solid var(--border);border-radius:16px}}
[data-testid="stAlertContainer"] *{{color:var(--text)!important}}
[data-testid="stHeader"] a,[data-testid="stHeader"] a *,[data-testid="stHeader"] button *{{color:var(--text)!important}}
@keyframes dialogIn{{from{{opacity:0;transform:translateY(24px) scale(.96)}}to{{opacity:1;transform:none}}}}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stBaseButton-pills"]{{
  background:var(--glass)!important;color:var(--text)!important;border:1px solid var(--border)!important;border-radius:999px!important;
  transition:transform .2s,box-shadow .25s,border-color .25s,background .25s}}
[data-testid="stBaseButton-secondary"] *,[data-testid="stBaseButton-pills"] *{{color:var(--text)!important}}
[data-testid="stBaseButton-secondary"]:hover,[data-testid="stBaseButton-pills"]:hover{{transform:translateY(-2px);border-color:#ff3d71!important;
  box-shadow:0 10px 26px rgba(255,61,113,.28)}}
[data-testid="stBaseButton-pillsActive"]{{background:var(--accent-grad)!important;border:none!important;border-radius:999px!important}}
[data-testid="stBaseButton-pillsActive"] *{{color:#fff!important}}
[data-testid="stBaseButton-secondary"]:disabled{{opacity:.35}}
[data-testid="stSegmentedControl"] button{{border-radius:999px}}
[data-testid="stToggle"] label{{gap:.6rem}}

/* ---------- barre du haut ---------- */
.mr-brand{{font-family:'Outfit',sans-serif;font-weight:800;font-size:1.9rem;letter-spacing:.18em;line-height:1;
  background:var(--accent-grad);background-size:200% 100%;-webkit-background-clip:text;background-clip:text;color:transparent!important;
  animation:flow 6s linear infinite}}
.mr-brand-sub{{color:var(--muted);font-size:.82rem;letter-spacing:.08em;margin-top:.25rem}}
@keyframes flow{{to{{background-position:200% 0}}}}

/* ---------- titres de section ---------- */
.mr-section{{font-family:'Outfit',sans-serif;font-size:1.65rem;font-weight:800;margin:2.4rem 0 1rem;position:relative;padding-bottom:.55rem;display:inline-block}}
.mr-section:after{{content:"";position:absolute;left:0;bottom:0;height:4px;border-radius:4px;background:var(--accent-grad);animation:grow 1s .2s cubic-bezier(.2,.8,.2,1) both}}
@keyframes grow{{from{{width:0}}to{{width:64%}}}}

/* ---------- héros : carrousel automatique ---------- */
.mr-hero{{position:relative;height:470px;border-radius:28px;overflow:hidden;box-shadow:0 30px 80px var(--shadow);border:1px solid var(--border);
  animation:rise .9s cubic-bezier(.2,.8,.2,1) both}}
.mr-slide{{position:absolute;inset:0;opacity:0;animation:slide var(--cycle) infinite;animation-delay:calc(var(--k) * 6s)}}
.mr-slide-bg{{position:absolute;inset:0;background-size:cover;background-position:center 25%;animation:kenburns var(--cycle) infinite;animation-delay:calc(var(--k) * 6s)}}
.mr-slide-ov{{position:absolute;inset:0;background:{p['hero_ov']}}}
.mr-slide-body{{position:relative;height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 3.4rem;max-width:720px}}
.mr-kicker{{font-weight:700;letter-spacing:.32em;text-transform:uppercase;font-size:.74rem;color:#ff3d71!important;animation:fadeup .8s both}}
.mr-hero-title{{font-family:'Outfit',sans-serif;font-weight:800;font-size:var(--fs,clamp(2.4rem,5.2vw,4.6rem));line-height:1;margin:.55rem 0 .9rem;
  background:var(--accent-grad);background-size:220% 100%;-webkit-background-clip:text;background-clip:text;color:transparent!important;animation:flow 7s linear infinite}}
.mr-hero-meta{{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}}
.mr-hero-text{{color:var(--muted)!important;font-size:1.02rem;line-height:1.6;margin:1rem 0 0;max-width:560px}}
.mr-slide-num{{position:absolute;right:3rem;top:50%;transform:translateY(-52%);font-family:'Outfit',sans-serif;font-weight:800;font-size:22rem;line-height:1;color:transparent!important;-webkit-text-stroke:2px var(--border);opacity:.9}}
.mr-progress{{position:absolute;left:0;bottom:0;height:4px;background:var(--accent-grad);animation:progress 6s linear infinite;z-index:3}}
.mr-dots{{position:absolute;right:1.6rem;bottom:1.4rem;display:flex;gap:.5rem;z-index:3}}
.mr-dots i{{width:9px;height:9px;border-radius:50%;background:var(--muted);opacity:.45;animation:dot var(--cycle) infinite;animation-delay:calc(var(--k) * 6s)}}
@keyframes slide{{0%{{opacity:0;transform:translateX(30px)}}3%,19%{{opacity:1;transform:none}}22%,100%{{opacity:0;transform:translateX(-30px)}}}}
@keyframes kenburns{{0%{{transform:scale(1.02)}}22%,100%{{transform:scale(1.16)}}}}
@keyframes progress{{from{{width:0}}to{{width:100%}}}}
@keyframes dot{{0%{{opacity:1;transform:scale(1.5);background:#ff3d71}}20%,100%{{opacity:.45;transform:scale(1)}}}}

/* ---------- compteurs, ruban défilant ---------- */
@property --n{{syntax:'<integer>';initial-value:0;inherits:false}}
.mr-stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:1.2rem 0 0}}
.mr-stat{{background:var(--glass);border:1px solid var(--border);border-radius:20px;padding:1.1rem 1.4rem;backdrop-filter:blur(12px);
  animation:rise .8s calc(var(--i)*.12s) both cubic-bezier(.2,.8,.2,1)}}
.mr-stat b{{display:block;font-family:'Outfit',sans-serif;font-size:2.5rem;font-weight:800;line-height:1.1;
  background:var(--accent-grad);-webkit-background-clip:text;background-clip:text;color:transparent!important;
  counter-reset:n var(--n);animation:count 2.2s .3s cubic-bezier(.1,.7,.2,1) forwards}}
.mr-stat b:after{{content:counter(n)}}
.mr-stat span{{color:var(--muted)!important;font-size:.82rem;letter-spacing:.14em;text-transform:uppercase}}
@keyframes count{{to{{--n:var(--to)}}}}
.mr-marquee{{overflow:hidden;white-space:nowrap;margin:1.6rem 0 .2rem;border-block:1px solid var(--border);padding:.8rem 0;
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent);mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent)}}
.mr-track{{display:inline-block;animation:marquee 70s linear infinite}}
.mr-marquee:hover .mr-track{{animation-play-state:paused}}
.mr-track span{{font-family:'Outfit',sans-serif;font-weight:600;font-size:1.05rem;color:var(--muted)!important;margin:0 1.4rem}}
.mr-track span:nth-child(3n){{color:var(--text)!important}}
.mr-track em{{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--accent-grad);margin:0 .2rem}}
@keyframes marquee{{to{{transform:translateX(-50%)}}}}

/* ---------- cartes d'affiches ---------- */
.mr-card{{position:relative;border-radius:18px;overflow:hidden;background:var(--surface);border:1px solid var(--border);
  box-shadow:0 8px 24px var(--shadow);transform-style:preserve-3d;
  transform:perspective(800px) rotateX(var(--rx,0deg)) rotateY(var(--ry,0deg)) translateY(var(--ty,0px));
  transition:transform .18s ease-out,box-shadow .3s,border-color .3s;animation:rise .7s calc(var(--i,0)*55ms) both cubic-bezier(.2,.8,.2,1);will-change:transform}}
.mr-card:hover{{--ty:-8px;box-shadow:0 26px 50px var(--shadow),0 0 0 1px rgba(255,61,113,.55);border-color:transparent}}
.mr-card:after{{content:"";position:absolute;inset:0;pointer-events:none;opacity:0;transition:opacity .3s;
  background:radial-gradient(260px circle at var(--mx,50%) var(--my,0%),rgba(255,255,255,.28),transparent 55%)}}
.mr-card:hover:after{{opacity:1}}
.mr-poster{{position:relative;aspect-ratio:2/3;background:var(--surface2);overflow:hidden}}
.mr-poster img{{width:100%;height:100%;object-fit:cover;display:block;transition:transform .8s cubic-bezier(.2,.8,.2,1)}}
.mr-card:hover .mr-poster img{{transform:scale(1.09)}}
.mr-badge{{position:absolute;top:10px;right:10px;background:rgba(8,9,14,.78);color:#fbbf24!important;font-weight:800;font-size:.8rem;
  padding:.22rem .6rem;border-radius:999px;backdrop-filter:blur(6px);border:1px solid rgba(255,255,255,.12)}}
.mr-info{{padding:.75rem .85rem .85rem}}
.mr-title{{font-weight:700;font-size:.95rem;line-height:1.25;height:2.5em;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}}
.mr-meta{{color:var(--muted)!important;font-size:.78rem;margin-top:.3rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mr-chip{{display:inline-block;padding:.22rem .8rem;margin:.18rem .35rem .18rem 0;border-radius:999px;font-size:.78rem;font-weight:600;
  background:var(--glass);border:1px solid var(--border);backdrop-filter:blur(6px);transition:transform .2s,border-color .2s}}
.mr-chip:hover{{transform:translateY(-2px);border-color:#ff3d71}}
.mr-score{{display:inline-block;font-weight:800;color:#f59e0b!important;font-size:1.05rem}}
.mr-muted{{color:var(--muted)!important;font-size:.9rem}}
@keyframes rise{{from{{opacity:0;transform:translateY(34px) scale(.97)}}to{{opacity:1;transform:none}}}}
@keyframes fadeup{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:none}}}}

/* ---------- histogramme des notes ---------- */
.mr-bars{{display:flex;align-items:flex-end;gap:.55rem;height:170px;margin:.4rem 0 .2rem;border-bottom:1px solid var(--border)}}
.mr-bar{{flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;height:100%}}
.mr-bar i{{display:block;width:100%;border-radius:8px 8px 0 0;background:var(--accent-grad);height:var(--h);transform-origin:bottom;
  animation:barup 1s calc(var(--i)*70ms) both cubic-bezier(.2,.8,.2,1)}}
.mr-bar small{{color:var(--muted)!important;font-size:.7rem;margin-top:.3rem;position:absolute}}
.mr-axis{{display:flex;gap:.55rem}}
.mr-axis span{{flex:1;text-align:center;color:var(--muted)!important;font-size:.72rem}}
@keyframes barup{{from{{transform:scaleY(0)}}to{{transform:scaleY(1)}}}}

/* ---------- profil : barres de genres floues ---------- */
.mr-gbars{{display:grid;gap:.7rem;margin:.6rem 0 1rem}}
.mr-grow{{display:grid;grid-template-columns:130px 1fr 230px;align-items:center;gap:1rem;
  animation:fadeup .6s calc(var(--i)*60ms) both cubic-bezier(.2,.8,.2,1)}}
.mr-gname{{font-weight:700}}
.mr-gtrack{{height:16px;border-radius:999px;background:var(--surface2);overflow:hidden;border:1px solid var(--border)}}
.mr-gfill{{height:100%;width:var(--w);border-radius:999px;transform-origin:left;animation:barx 1.1s calc(var(--i)*70ms) both cubic-bezier(.2,.8,.2,1)}}
.mr-gfill.eleve{{background:linear-gradient(90deg,#ff3d71,#ff8a3d)}}
.mr-gfill.moyen{{background:linear-gradient(90deg,#8b5cf6,#6366f1)}}
.mr-gfill.faible{{background:linear-gradient(90deg,#22d3ee,#38bdf8)}}
.mr-glevel{{white-space:nowrap;font-size:.76rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)!important}}
.mr-glevel b{{color:var(--text)!important}}
@keyframes barx{{from{{transform:scaleX(0)}}to{{transform:scaleX(1)}}}}
.mr-pill{{display:inline-block;margin-top:.45rem;padding:.2rem .8rem;border-radius:999px;font-size:.78rem;font-weight:700;
  background:var(--accent-grad);color:#fff!important;letter-spacing:.04em}}
.mr-step{{display:flex;align-items:center;gap:.8rem;margin:1.4rem 0 .6rem}}
.mr-step i{{font-style:normal;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:800;background:var(--accent-grad);color:#fff!important}}
.mr-step span{{font-family:'Outfit',sans-serif;font-weight:700;font-size:1.2rem}}
.mr-meter{{height:10px;border-radius:999px;background:var(--surface2);border:1px solid var(--border);overflow:hidden;margin:.4rem 0 1rem}}
.mr-meter i{{display:block;height:100%;width:var(--w);background:var(--accent-grad);border-radius:999px;transition:width .6s cubic-bezier(.2,.8,.2,1)}}
@media (max-width:900px){{.mr-grow{{grid-template-columns:100px 1fr}}.mr-glevel{{display:none}}}}

/* ---------- halo qui suit la souris ---------- */
#mr-glow{{position:fixed;top:0;left:0;width:520px;height:520px;margin:-260px 0 0 -260px;border-radius:50%;pointer-events:none;z-index:0;
  background:radial-gradient(circle,rgba(255,61,113,.16),rgba(124,58,237,.10) 40%,transparent 68%);transition:transform .12s linear;will-change:transform}}
.mr-foot{{color:var(--muted)!important;font-size:.8rem;margin-top:3rem;text-align:center;letter-spacing:.06em}}
@media (max-width:900px){{.mr-hero{{height:520px}}.mr-slide-body{{padding:0 1.6rem}}.mr-stats{{grid-template-columns:1fr}}}}
@media (prefers-reduced-motion:reduce){{*,*:before,*:after{{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}}}
</style>
"""


# Effets de souris : inclinaison 3D des cartes, reflet lumineux et halo qui suit le curseur.
# Le script s'exécute une seule fois dans la page parente (délégation d'événements).
JS = """
<script>
(function(){
  const w = window.parent, d = w.document;
  if (w.__mrFx) return; w.__mrFx = true;
  let glow = d.getElementById('mr-glow');
  if (!glow){ glow = d.createElement('div'); glow.id = 'mr-glow'; d.body.appendChild(glow); }
  d.addEventListener('mousemove', function(e){
    glow.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px)';
    const c = e.target.closest ? e.target.closest('.mr-card') : null;
    if (!c) return;
    const r = c.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    c.style.setProperty('--ry', ((x - 0.5) * 16).toFixed(2) + 'deg');
    c.style.setProperty('--rx', ((0.5 - y) * 16).toFixed(2) + 'deg');
    c.style.setProperty('--mx', (x * 100).toFixed(1) + '%');
    c.style.setProperty('--my', (y * 100).toFixed(1) + '%');
  }, {passive: true});
  d.addEventListener('mouseout', function(e){
    const c = e.target.closest ? e.target.closest('.mr-card') : null;
    if (c && !c.contains(e.relatedTarget)){ c.style.setProperty('--rx', '0deg'); c.style.setProperty('--ry', '0deg'); }
  });
})();
</script>
"""
