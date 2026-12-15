// Cambridge Engineering first-year report: A4 portrait, 11pt, 1.5 spacing.
#set document(
  title: "Investigating the Functional Role of Gamma Oscillations in the Brain",
  author: "Eoin Murray",
  keywords: ("gamma oscillations", "PING", "spiking neural networks", "first-year report"),
)
#set page(paper: "a4", margin: 25mm, numbering: "1", number-align: center)
#set text(font: "Times New Roman", size: 11pt, lang: "en", region: "GB",
  top-edge: 0.8em, bottom-edge: 0.2em)
// Times New Roman's measured 0.8em line metrics plus 0.7em leading give 16.5pt baselines.
#set par(leading: 0.7em, spacing: 1.2em, justify: true)
#set heading(numbering: none)
#show heading.where(level: 1): set text(size: 16pt, weight: "bold")
#show heading.where(level: 2): set text(size: 13pt, weight: "bold")
#show heading: set block(above: 1.2em, below: 0.6em)
#set math.equation(numbering: "(1)")
#show math.equation: set text(font: "New Computer Modern Math")
#show footnote.entry: set text(size: 10pt)
#show raw: set text(font: "Menlo", size: 11pt)
#show link: set text(fill: rgb("203d59"))
#set list(indent: 1.2em, body-indent: 0.5em, spacing: 0.5em)
#set enum(indent: 1.2em, body-indent: 0.5em, spacing: 0.5em)
#set table(inset: 6pt, stroke: 0.4pt + rgb("cccccc"), align: left)
#show table.cell: set par(justify: false)
#show table.cell: set text(hyphenate: false)
#show table.cell.where(y: 0): set text(weight: "bold")

// FIGURE_RATIOS

#let report-figure(id, path, caption) = block(breakable: false, above: 1em, below: 1em)[
  #align(center)[
    #layout(size => image(path, width: calc.min(size.width, 135mm * figure-ratios.at(path))))
  ]
  #v(0.6em)
  #caption
  #label(id)
]

#let report-table(id, body, caption) = block(breakable: false, above: 1em, below: 1em)[
  #body
  #v(0.6em)
  #caption
  #label(id)
]

#let proposal-card(header, body) = block(
  breakable: true, inset: 10pt, above: 1em, below: 1em,
  stroke: 0.5pt + rgb("c5cbd0"), fill: rgb("f7f8f9"), radius: 3pt,
)[
  #block(sticky: true, breakable: false)[#header]
  #body
]

#page(numbering: none)[
  #align(center)[
    #v(34mm)
    #text(size: 24pt, weight: "bold")[Investigating the Functional Role of Gamma Oscillations in the Brain]
    #v(14mm)
    #text(size: 15pt)[First-Year PhD Report]
    #v(18mm)
    #text(size: 14pt)[Eoin Murray]
    #v(6mm)
    Department of Engineering \
    University of Cambridge
    #v(18mm)
    December 2026
  ]
]

#counter(page).update(1)
#set page(numbering: "i")
#outline(title: [Contents], depth: 2)
#pagebreak()
#counter(page).update(1)
#set page(numbering: "1")

// REPORT_BODY
