// Soutenance — Sujet 8 : répartir le trafic avec des actions continues.
// Thème vert « matcha » (Touying), format 3:2, police sans serif.
// Compilation : make slides   (ou : typst compile --root .. main.typ)
// Tous les chiffres viennent des CSV de results/csv (voir le rapport).

#import "@preview/touying:0.7.4": *

// ---------------------------------------------------------------- couleurs
#let green = rgb("#5E8B65")
#let light-green = rgb("#E3EDE4")
#let grey = rgb("#6B6B6B")
#let light-grey = rgb("#EFEFEF")

// ---------------------------------------------------------------- gabarits
#let slide(title: auto, ..args) = touying-slide-wrapper(self => {
  if title != auto { self.store.title = title }
  let header(self) = {
    set align(top)
    show: components.cell.with(fill: green, inset: (x: 1.1em, y: 0.55em))
    set align(horizon)
    set text(fill: white.transparentize(15%), size: 18pt)
    utils.display-current-heading(level: 1)
    linebreak()
    set text(fill: white, size: 32pt, weight: "bold")
    if self.store.title != none { utils.call-or-display(self, self.store.title) } else { utils.display-current-heading(level: 2) }
  }
  let footer(self) = {
    set align(bottom)
    show: pad.with(x: 1em, y: 0.5em)
    set text(fill: grey, size: 14pt)
    [Répartir le trafic avec des actions continues · IA]
    h(1fr)
    context utils.slide-counter.display() + " / " + utils.last-slide-number
  }
  self = utils.merge-dicts(self, config-page(header: header, footer: footer))
  touying-slide(self: self, ..args.named(), ..args.pos().map(b => box(width: 100%, height: 100%, align(horizon, b)))) 
})

#let focus-slide(body) = touying-slide-wrapper(self => {
  self = utils.merge-dicts(self, config-page(fill: green, margin: 2em, header: none, footer: none))
  set text(fill: white, size: 40pt, weight: "bold")
  touying-slide(self: self, align(center + horizon, body))
})

#show: touying-slides.with(
  config-page(width: 25.4cm, height: 16.93cm, margin: (top: 3.1cm, bottom: 1.3cm, x: 1.2cm)),
  config-common(slide-fn: slide, new-section-slide-fn: none),
  config-colors(primary: green, neutral-lightest: white, neutral-darkest: black),
  config-store(title: none),
)

#set text(font: "Noto Sans", lang: "fr", size: 24pt)
#set par(justify: false)
#set table(stroke: 0.6pt + rgb("#B9C9BB"), inset: 10pt)
#show table.cell.where(y: 0): set text(weight: "bold", fill: white)
#show strong: set text(fill: green)

// ---------------------------------------------------------------- chapitres
#let chapters = ([Introduction], [Méthodes], [Résultats], [Discussion], [Conclusion])
// cur = 0 : plan général ; cur = i : titre du chapitre i sur fond vert
#let chapter-slide(cur) = touying-slide-wrapper(self => {
  if cur > 0 {
    self = utils.merge-dicts(self, config-page(fill: green, margin: 2cm, header: none, footer: none))
    return touying-slide(self: self, box(width: 100%, height: 100%, align(center + horizon,
      text(size: 44pt, weight: "bold", fill: white, chapters.at(cur - 1)))))
  }
  self = utils.merge-dicts(self, config-page(margin: (top: 1.2cm, bottom: 1.2cm, x: 3cm), header: none))
  touying-slide(self: self, box(width: 100%, height: 100%, align(center + horizon, stack(spacing: 0.9em,
    text(size: 36pt, weight: "bold", fill: green)[#if cur == 0 [Plan] else [Chapitre #cur]],
    v(0.8em),
    ..chapters.enumerate().map(((i, name)) => {
      let on = cur == 0 or cur == i + 1
      let fill = if cur != 0 and on { green } else { none }
      let fg = if cur != 0 and on { white } else if on { black } else { grey.lighten(30%) }
      rect(width: 14cm, inset: (x: 14pt, y: 9pt), radius: 8pt, fill: fill, stroke: if cur != 0 and on { none } else { 1pt + if on { green } else { light-grey } },
        grid(columns: (1.4cm, 1fr), align: (center + horizon, left + horizon),
          circle(radius: 15pt, fill: if on { if cur == 0 { green } else { white } } else { light-grey }, stroke: none,
            align(center + horizon, text(size: 20pt, weight: "bold", fill: if cur != 0 and on { green } else if on { white } else { grey }, str(i + 1)))),
          text(size: 26pt, weight: if cur != 0 and on { "bold" } else { "regular" }, fill: fg, name)))
    })))))
})

// ---------------------------------------------------------------- composants
#let card(body, fill: light-green, line: green, width: 100%, height: auto) = rect(
  fill: fill, stroke: 1.2pt + line, radius: 8pt, inset: 14pt, width: width, height: height,
  align(center + horizon, body))
#let dark(body, width: 100%, height: auto) = card(fill: green, width: width, height: height, text(fill: white, weight: "bold", body))
#let arr = text(fill: green, size: 30pt, sym.arrow.r)
#let arrd = text(fill: green, size: 30pt, sym.arrow.b)
#let note(body) = text(size: 18pt, fill: grey, body)
#let fig(name, ..args) = image("../results/figures/" + name + ".pdf", ..args)
#let msg(body) = align(center, rect(fill: light-green, stroke: none, radius: 6pt, inset: (x: 16pt, y: 10pt), text(size: 22pt, body)))

// schémas : boîtes et flèches placées sur un canevas (coordonnées en cm)
#let bx(x, y, w, h, body, kind: "light") = place(dx: x * 1cm, dy: y * 1cm, rect(width: w * 1cm, height: h * 1cm, radius: 8pt,
  fill: if kind == "dark" { green } else if kind == "grey" { light-grey } else { light-green },
  stroke: 1.2pt + (if kind == "grey" { grey } else { green }),
  align(center + horizon, if kind == "dark" { text(fill: white, weight: "bold", body) } else { body })))
#let seg(x1, y1, x2, y2, dash: none) = place(line(start: (x1 * 1cm, y1 * 1cm), end: (x2 * 1cm, y2 * 1cm),
  stroke: (paint: green, thickness: 2.5pt, dash: dash, cap: "round")))
#let head(x, y, dir) = {
  let (a, b) = if dir == "r" { ((-0.45, -0.25), (-0.45, 0.25)) } else if dir == "l" { ((0.45, -0.25), (0.45, 0.25)) }
    else if dir == "d" { ((-0.25, -0.45), (0.25, -0.45)) } else { ((-0.25, 0.45), (0.25, 0.45)) }
  place(polygon(fill: green, stroke: none, (x * 1cm, y * 1cm), ((x + a.at(0)) * 1cm, (y + a.at(1)) * 1cm), ((x + b.at(0)) * 1cm, (y + b.at(1)) * 1cm)))
}
#let lbl(x, y, body) = place(dx: x * 1cm, dy: y * 1cm, box(inset: 4pt, body))

// chiffre clé
#let bignum(n, label, color: green) = align(center, stack(spacing: 0.35em,
  text(size: 44pt, weight: "bold", fill: color, n),
  text(size: 18pt, fill: grey, label)))

// barres horizontales : (étiquette, valeur, texte, mise en avant)
#let hbars(rows, vmax: 1.0, label-w: 6.2cm) = grid(
  columns: (label-w, 1fr, 2.4cm), column-gutter: 10pt, row-gutter: 9pt, align: horizon,
  ..rows.map(r => (
    text(size: 20pt, weight: if r.at(3) { "bold" } else { "regular" }, r.at(0)),
    box(width: 100%, height: 22pt, {
      place(rect(width: 100%, height: 22pt, fill: light-grey, stroke: none, radius: 3pt))
      place(rect(width: r.at(1) / vmax * 100%, height: 22pt, fill: if r.at(3) { green } else { grey.lighten(35%) }, stroke: none, radius: 3pt))
    }),
    text(size: 20pt, weight: if r.at(3) { "bold" } else { "regular" }, r.at(2)),
  )).flatten())

// étape numérotée
#let step(n, title, body) = rect(width: 100%, height: 4cm, inset: 12pt, radius: 8pt, fill: light-green, stroke: 1.2pt + green,
  align(top, stack(spacing: 0.5em,
    grid(columns: (auto, 1fr), column-gutter: 0.4em, align: horizon,
      circle(radius: 13pt, fill: green, stroke: none, align(center + horizon, text(fill: white, size: 18pt, weight: "bold", n))),
      text(weight: "bold", size: 21pt, title)),
    text(size: 19pt, body))))

// ================================================================ titre
#touying-slide-wrapper(self => {
  self = utils.merge-dicts(self, config-page(margin: (top: 0.5cm, bottom: 0.6cm, x: 1.2cm), header: none, footer: none))
  touying-slide(self: self, {
    set align(center)
    image("esi_logo.png", height: 3.2cm)
    v(1fr)
    block(fill: green, width: 92%, inset: (y: 0.5em, x: 0.6em), radius: 0.5em,
      text(size: 32pt, fill: white, weight: "bold")[Répartir le trafic avec des actions continues])
    text(size: 20pt, fill: grey)[Un Acteur-Critique gaussien pour l'ingénierie de trafic · Sujet 8]
    v(1fr)
    set text(size: 18pt)
    grid(columns: (2.6fr, 1fr), column-gutter: 0.8cm, align: top,
      stack(spacing: 0.5em, text(weight: "bold", fill: green)[Réalisé par],
        grid(columns: (auto, auto), column-gutter: 1.2cm, row-gutter: 0.5em, align: left,
          [BOUKAKIOU Rayan], [LADOUL Mahdi],
          [HAMROUN Mouhamed Ali], [SOUAYEB Oussama],
          [HAMZA Omar], [ZIADI Idriss Yacine])),
      stack(spacing: 0.5em, text(weight: "bold", fill: green)[Encadré par], [Dr. MEZIANI Lila],
        v(0.3em), text(weight: "bold", fill: green)[Module], [IA · 3#super[e] année Master]))
    v(1fr)
    text(fill: grey)[Décembre 2026]
  })
})

// ================================================================ introduction
#slide(title: [Plan])[
  #let items = (
    ([Introduction], [problème \ hypothèses]),
    ([Méthodes], [modèle, agent \ protocole]),
    ([Résultats], [MLU, pics \ coûts]),
    ([Discussion], [causes \ de l'échec]),
    ([Conclusion], [bilan \ perspectives]),
  )
  #box(width: 100%, {
    place(dy: 0.9cm, line(start: (10%, 0pt), end: (90%, 0pt), stroke: 3pt + green.lighten(50%)))
    grid(columns: (1fr,) * 5, column-gutter: 0.2cm, row-gutter: 0.5cm, align: center + top,
      ..items.enumerate().map(((i, it)) => circle(radius: 0.9cm, fill: green, stroke: 3pt + white,
        align(center + horizon, text(size: 30pt, weight: "bold", fill: white, str(i + 1))))),
      ..items.map(it => text(size: 21pt, weight: "bold", it.at(0))),
      ..items.map(it => text(size: 18pt, fill: grey, it.at(1))),
    )
  })
]

= Introduction

#chapter-slide(1)

== Le problème : répartir une demande

#align(center, box(width: 21cm, height: 6.6cm, {
  let node(x, y, t, fill: white) = place(dx: x - 0.75cm, dy: y - 0.75cm,
    circle(radius: 0.75cm, fill: fill, stroke: 2pt + green, align(center + horizon, text(size: 22pt, weight: "bold", fill: if fill == white { green } else { white }, t))))
  let ln(x1, y1, x2, y2, w) = place(line(start: (x1, y1), end: (x2, y2), stroke: w + green))
  let lab(x, y, t) = place(dx: x, dy: y, box(fill: white, inset: 4pt, text(size: 22pt, weight: "bold", t)))
  ln(1cm, 3.3cm, 10.5cm, 0.8cm, 9pt); ln(10.5cm, 0.8cm, 20cm, 3.3cm, 9pt)
  ln(1cm, 3.3cm, 20cm, 3.3cm, 5pt)
  ln(1cm, 3.3cm, 10.5cm, 5.8cm, 2pt); ln(10.5cm, 5.8cm, 20cm, 3.3cm, 2pt)
  node(1cm, 3.3cm, "S", fill: green); node(20cm, 3.3cm, "D", fill: green)
  node(10.5cm, 0.8cm, ""); node(10.5cm, 5.8cm, "")
  lab(3.6cm, 0.6cm, "60 %"); lab(4.6cm, 2.75cm, "30 %"); lab(3.6cm, 4.9cm, "10 %")
}))
#v(0.3em)
#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  card[Action : *parts* $x_(p k) in [0, 1]$, toutes les 15 min],
  card[Objectif : minimiser la *MLU* \ #text(size: 18pt, fill: grey)[utilisation du lien le plus chargé]])

== Question et hypothèses

#msg[Un Acteur-Critique continu répartit-il mieux qu'une règle fixe ?]
#v(0.8em)
#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  card(height: 5cm)[
    #text(weight: "bold", size: 28pt, fill: green)[H1] \
    AC *≥ 10 %* sous l'ECMP \
    #note[répartition égale sur 3 chemins]],
  card(height: 5cm)[
    #text(weight: "bold", size: 28pt, fill: green)[H2] \
    AC sous le *LP statique* \
    #note[optimum figé sur la matrice moyenne]])
#v(0.5em)
#align(center, note[Figées avant les expériences · Wilcoxon apparié + Holm · 30 jours de test])

// ================================================================ méthodes

= Méthodes

#chapter-slide(2)

== Boucle de décision

#align(center, box(width: 22cm, height: 9.4cm, {
  bx(14, 0, 7, 1.9, kind: "grey")[*Trafic* $d(t)$ \ #note[diurne + pics]]
  bx(0.5, 3, 7, 3, kind: "dark")[Agent \ Acteur-Critique]
  bx(14, 3, 7, 3)[*Réseau* \ #note[$ell = A^T (d dot.o x) + b$]]
  seg(17.5, 1.9, 17.5, 2.95); head(17.5, 3, "d")
  seg(7.5, 4.5, 13.95, 4.5); head(14, 4.5, "r")
  lbl(9.2, 3.35, text(size: 22pt, weight: "bold", fill: green)[parts $x$])
  seg(17.5, 6, 17.5, 7.2); seg(17.5, 7.2, 4, 7.2); seg(4, 7.2, 4, 6.05); head(4, 6, "u")
  lbl(4.6, 7.5, text(size: 20pt)[état $d, u$ à $t-1$, heure #h(0.3em) · #h(0.3em) récompense $r = -"MLU"$])
}))
#align(center, note[1 pas = 15 min · 96 pas par jour · demande courante inconnue])

== Deux réseaux à capacités hétérogènes

#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  card(height: 5.5cm)[
    #text(size: 28pt, weight: "bold")[toy6] \
    6 nœuds · 9 liens \
    #note[anneau rapide + cordes faibles]],
  card(height: 5.5cm)[
    #text(size: 28pt, weight: "bold")[abilene10] \
    10 nœuds · 16 liens \
    #note[cœur 40 · raccourcis à 10]])
#v(0.8em)
#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.8cm,
  bignum("K = 3", [chemins par paire]),
  bignum("4", [niveaux de charge]),
  bignum("30", [jours de test par case]))
#v(0.4em)
#msg[Le plus court chemin traverse les liens faibles]

== Deux formes d'action

#grid(columns: (1fr, 1fr), column-gutter: 1.2cm, align: top,
  stack(spacing: 0.4em,
    dark[A · parts par chemin],
    card[$a in [-1, 1]^(P times K)$], align(center, arrd),
    card[softmax masqué, $tau = 3$], align(center, arrd),
    card[parts $x_(p k)$],
    align(center, note[36 / 72 dim. · expressive])),
  stack(spacing: 0.4em,
    dark[B · poids des liens],
    card[$a in [-1, 1]^(|E|)$], align(center, arrd),
    card[poids $w_e = e^(2 a_e)$, softmin], align(center, arrd),
    card[parts $x_(p k)$],
    align(center, note[18 / 32 dim. · déployable OSPF])))

== Acteur-Critique gaussien

#align(center, box(width: 22.4cm, height: 9cm, {
  bx(0, 3.15, 2.6, 2.7, kind: "dark")[état \ $s$]
  // branche acteur
  bx(4, 0.3, 4.6, 2.2)[*Acteur* \ #note[MLP 2×64]]
  bx(10.2, 0.3, 5.4, 2.2)[$u tilde cal(N)(mu, sigma^2)$]
  bx(17.2, 0.3, 5.2, 2.2)[action \ $a = tanh u$]
  // branche critique
  bx(4, 6.5, 4.6, 2.2)[*Critique* \ #note[MLP 2×64]]
  bx(10.2, 6.5, 5.4, 2.2)[valeur $V(s)$]
  bx(17.2, 6.5, 5.2, 2.2)[avantage \ GAE $hat(A)$]
  // état vers les deux réseaux
  seg(2.6, 4.5, 3.2, 4.5); seg(3.2, 1.4, 3.2, 7.6)
  seg(3.2, 1.4, 3.95, 1.4); head(4, 1.4, "r"); seg(3.2, 7.6, 3.95, 7.6); head(4, 7.6, "r")
  seg(8.6, 1.4, 10.15, 1.4); head(10.2, 1.4, "r"); seg(15.6, 1.4, 17.15, 1.4); head(17.2, 1.4, "r")
  seg(8.6, 7.6, 10.15, 7.6); head(10.2, 7.6, "r"); seg(15.6, 7.6, 17.15, 7.6); head(17.2, 7.6, "r")
  // signal d'apprentissage
  seg(19.8, 6.5, 19.8, 4.5, dash: "dashed"); seg(19.8, 4.5, 6.3, 4.5, dash: "dashed"); seg(6.3, 4.5, 6.3, 2.55, dash: "dashed"); head(6.3, 2.5, "u")
  lbl(7.2, 3.3, text(size: 20pt)[mise à jour : $hat(A)$ pondère $log pi(a|s)$])
}))
#align(center, note[Codé par le groupe (PyTorch) · comparé à SAC et TD3])

== Protocole expérimental

#v(0.3em)
#grid(columns: (1fr, 1fr, 1fr, 1fr), column-gutter: 0.3cm, align: horizon,
  step("1", [Entraîner], [150 000 pas \ 5 seeds]),
  step("2", [Choisir], [meilleur \ en validation]),
  step("3", [Tester], [30 jours \ × 4 charges]),
  step("4", [Comparer], [Wilcoxon \ + Holm]))
#v(0.8em)
#align(center, text(size: 22pt)[*Références* : ECMP · LP statique · LP$(t-1)$ · LP oracle])
#align(center, note[LP oracle = borne inférieure (connaît la demande courante)])

// ================================================================ résultats

= Résultats

#chapter-slide(3)

== Vue d'ensemble selon la charge

#grid(columns: (1.5fr, 1fr), column-gutter: 0.6cm, align: horizon,
  fig("central_mlu_vs_load", width: 100%),
  stack(spacing: 0.8em,
    card[Agents entre *ECMP* et *LP*],
    card[Écart à l'oracle *stable* selon la charge],
    align(center, note[toy6 à gauche · abilene10 à droite])))

== Abilene, charge 0,9

#v(0.4em)
#hbars((
  ([ECMP-K], 0.939, "0,939", false),
  ([AC (150 k pas)], 0.537, "0,537", true),
  ([SAC], 0.512, "0,512", false),
  ([LP statique], 0.489, "0,489", false),
  ([AC long (2 M pas)], 0.478, "0,478", true),
  ([LP$(t-1)$], 0.465, "0,465", false),
  ([LP oracle], 0.438, "0,438", false),
))
#v(0.6em)
#align(center, note[MLU moyenne, test avec pics · plus bas = mieux])
#v(0.2em)
#msg[L'AC bat l'ECMP, pas les LP]

== Verdict des hypothèses

#v(0.6em)
#grid(columns: (1fr, 1fr), column-gutter: 1.2cm,
  card(height: 7.4cm)[
    #text(size: 28pt, weight: "bold")[H1 · soutenue] \ #v(0.3em)
    #text(size: 44pt, weight: "bold", fill: green)[−42 %] \
    MLU vs ECMP \
    #note[6 cases sur 6 · 5 seeds sur 5 \ $p_"Holm" = 5,6 dot 10^(-9)$]],
  card(fill: light-grey, line: grey, height: 7.4cm)[
    #text(size: 28pt, weight: "bold")[H2 · rejetée] \ #v(0.3em)
    #text(size: 44pt, weight: "bold", fill: grey)[+10 à +25 %] \
    au-dessus du LP statique \
    #note[aucune seed ne le bat]])

== Une politique presque fixe

#grid(columns: (1.55fr, 1fr), column-gutter: 0.8cm, align: horizon,
  fig("splits_spike", width: 100%),
  stack(spacing: 1.2em,
    bignum("10 %", [pics résorbés par l'AC]),
    bignum("100 %", [par LP$(t-1)$], color: grey),
    bignum("6×", [moins de changements de routage])))
#v(0.3em)
#msg[L'AC garde 96 % sur un chemin, pics compris]

== Forme A ou forme B ?

#align(center, fig("action_forms", width: 70%))
#v(0.3em)
#grid(columns: (1fr, 1fr), column-gutter: 1cm,
  card[*A* gagne sur abilene10],
  card[*B* en OSPF : −1 à −4 %])

== Coût : l'AC est rapide

#v(0.6em)
#grid(columns: (1fr, 1fr), column-gutter: 1.2cm,
  card(height: 6.4cm)[
    Entraînement \ #v(0.3em)
    #text(size: 44pt, weight: "bold", fill: green)[23 s] \
    #note[SAC : 1 764 s (×77)]],
  card(height: 6.4cm)[
    Décision \ #v(0.3em)
    #text(size: 44pt, weight: "bold", fill: green)[0,04 ms] \
    #note[LP : 3,33 ms (×90)]])
#v(0.6em)
#msg[Mais 3 ms restent négligeables devant 15 min]

== Robustesse hors distribution

#v(0.4em)
#hbars((
  ([ECMP-K], 1.215, "1,215", false),
  ([AC long], 0.870, "0,870", true),
  ([AC], 0.785, "0,785", true),
  ([LP statique], 0.680, "0,680", false),
  ([SAC], 0.672, "0,672", false),
  ([LP$(t-1)$], 0.500, "0,500", false),
  ([LP oracle], 0.465, "0,465", false),
), vmax: 1.25)
#v(0.6em)
#align(center, note[abilene10 · autre matrice · pics ×5 à ×6 · sans réentraînement])
#v(0.2em)
#msg[Écart de l'AC à l'oracle : +22 % → +69 %]

// ================================================================ discussion

= Discussion

#chapter-slide(4)

== Pourquoi l'agent ignore l'état

#v(0.6em)
#grid(columns: (1fr, 1fr, 1fr), column-gutter: 0.8cm,
  card(height: 6.6cm)[
    #text(size: 40pt, fill: green)[1] \
    *Signal bruité* \
    #note[la demande domine l'avantage ; $gamma = 0$ aide (−2 %)]],
  card(height: 6.6cm)[
    #text(size: 40pt, fill: green)[2] \
    *Exploration globale* \
    #note[un même $sigma$ pour 36 à 72 dimensions]],
  card(height: 6.6cm)[
    #text(size: 40pt, fill: green)[3] \
    *Softmax saturé* \
    #note[$tau = 1$ : gain de 1,5 à 5,5 % seulement]])
#v(0.6em)
#msg[Problème presque myope : un LP réactif suffit]

// ================================================================ conclusion

= Conclusion

#chapter-slide(5)

== Conclusion et perspectives

#grid(columns: (1fr, 1fr), column-gutter: 1.2cm,
  stack(spacing: 0.5em,
    dark[Ce que nous retenons],
    card[*−42 %* de MLU vs ECMP],
    card[Fixe, pas adaptative],
    card[Rapide, battu par les LP]),
  stack(spacing: 0.5em,
    card(fill: green)[#text(fill: white, weight: "bold")[Perspectives]],
    card(fill: light-grey, line: grey)[Exploration selon l'état],
    card(fill: light-grey, line: grey)[Modèles sur graphes],
    card(fill: light-grey, line: grey)[Grands réseaux, LP lent]))

#focus-slide[
  Merci de votre attention \
  #v(0.4em)
  #text(size: 28pt, weight: "regular")[Questions ?]
]
