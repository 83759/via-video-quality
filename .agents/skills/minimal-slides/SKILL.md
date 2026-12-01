---
name: minimal-slides
description: Design rules for minimal presentation slides, with three colors, one title, and one visualization per slide. Use whenever making, finishing, or restyling slides or a talk deck, in any format or tool.
---

# Minimal Slides

A slide is one title and one picture. The speaker says the rest.

## Color

- Use exactly three colors: red `#FF0000`, white `#FFFFFF`, and black
  `#000000`. Use those exact values everywhere. No grays, tints, gradients,
  shadows, or transparency.
- Every slide has a white background.
- Use red only as a highlight fill: a filled box, bar, or table row. Never use
  red text or red outlines.
- All text is black, including text that sits on a red fill.
- Highlight one thing per slide: the thing that slide is about. Don't use red to
  mark every best score.
- Other shapes are black fills or white fills with thin black outlines.

## Text

- Give each slide one title, written as a title, not a sentence: "The Task",
  "Results by Region", "Where the Model Fails". Keep it
  to 10 words at most.
- No periods anywhere.
- Put no text outside the visualization except the title, the logo, and the
  slide number.
- Keep labels inside the visualization short, about one to three words. This
  is a guideline, not a hard limit: a slightly longer label is fine when it is
  clearer, such as an equation or a value written as "Kernel = 3".
- Spell out jargon instead of abbreviating it ("Average precision", not "AP").
  Name the subject whenever a number could belong to more than one thing.
- Write plainly, the way a person would say it. Avoid marketing words and
  phrases like "Key insights", "Unlocking", or "Deep dive".
- Explanations, caveats, exact numbers, and the source of every number go in
  the speaker notes.

## Typography

- Use one sans-serif family. Use the template's font if there is one. Otherwise pick a clear, strong sans.
- Sizes on a 1280×720 canvas:
  - Title: 40 px bold.
  - Cover title: 64 px bold.
  - Box labels: 30 px bold.
  - Axis and row labels: 26–30 px.
  - Values on bars: 20–30 px.
  - Chart caption: 22 px.
  - Slide number: 24 px bold.
- Center text inside boxes. Left-align everything else.

## Layout

- 16:9 with 64 px side margins. Content never touches the edges.
- Content slides:
  - Logo top-left, about 20 px high.
  - Slide number top-right, black and bold.
  - Title below the logo, about 96 px from the top, or 64 px without a logo.
- Cover and closing slides: a larger logo (about 40 px), a large title around the
  vertical middle, and no number.
- Leave clear space between the title and the visualization. Give the
  visualization the middle of the slide and let it fill the width.

## Visualizations

At most one per slide. Keep plots as plain as possible: no gridlines, no tick
marks, no axis titles, no chart borders, and no 3D. Add a short caption above
the chart (for example "Revenue") only when it isn't obvious what the numbers
are. Print values directly at the end of bars, with two decimals.

| Content | Form |
| --- | --- |
| Process or pipeline | Row of boxes joined by thin arrows. The step that matters is filled red. |
| Definition with several parts | One box branching into a column of boxes |
| Several options across several categories | One grouped bar chart covering every category. The other options use outlined white and black bars, the main one red, with a small legend at the top right. |
| Two or three numbers | Horizontal bars with labels on the left. The bar that matters is red, the others black. |
| Part of a whole | Outlined bar for the total with a red filled part and a "4/11" label |
| A few rows of facts | Plain table with one rule under the header and the row that matters filled red |

Prefer one combined plot over several small ones.

## Structure

Default order for a talk:

1. Cover: title only
2. The problem: input → process → output
3. Any term the audience needs explained
4. One slide per approach or idea, in a logical order
5. One combined comparison
6. One slide per finding
7. Closing slide: the next step

One claim per slide. If a slide needs two sentences to explain, split it or move
the explanation to the notes.

## Templates

When there is an institutional template, take only its layout: the logo
position, the number position, and the font. Leave out photo backgrounds,
header text, and colored text unless the user asks for them. Trace the logo as
vector art in the template's red, rather than pasting a raster image. If the
template needs a login to download, ask the user to put it in the project.

## Formats

- Keep one source for the deck so that every format matches.
- If an HTML viewer is made, it fills the window without scrolling and has no
  buttons or progress bar. Control it from the keyboard only:
  - → / Space / Enter: next slide.
  - ←: previous slide.
  - Home / End: first and last slide.
  - F: fullscreen.
  - `#N` in the URL opens slide N.

## Checking

Render every slide and look at it before handing it over. Check for overlaps,
cramped labels, a chart crowding the title, empty regions, and colors outside
the palette. Check that labels stay short and titles stay within 10 words. When the user says
something is unclear or crowded, the fix is usually to delete something.
