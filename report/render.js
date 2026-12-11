// Render report/content.json -> report.docx (A4, Arial 11pt). Blocks:
// {t:"title"|"h1"|"h2"|"p"|"bullets"|"table"|"img"|"caption"|"break", ...}
// Inline **bold** and `code` are supported in text.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, ImageRun, AlignmentType, LevelFormat, PageBreak, Footer, PageNumber, BorderStyle,
} = require("docx");

const [, , inFile, outFile] = process.argv;
const content = JSON.parse(fs.readFileSync(inFile, "utf8"));
const base = path.dirname(inFile);
const PAGE_W = 11906, MARGIN = 1134;                 // A4, 2 cm margins
const TEXT_W = PAGE_W - 2 * MARGIN;

function runs(text, opts = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...opts }));
    const s = m[0];
    if (s.startsWith("**")) out.push(new TextRun({ text: s.slice(2, -2), bold: true, ...opts }));
    else out.push(new TextRun({ text: s.slice(1, -1), font: "Consolas", size: (opts.size || 21) - 2, ...opts }));
    last = m.index + s.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...opts }));
  return out;
}

function table(b) {
  const n = b.header.length;
  const widths = b.widths ? b.widths.map(w => Math.round(w * TEXT_W)) : Array(n).fill(Math.floor(TEXT_W / n));
  const diff = TEXT_W - widths.reduce((a, c) => a + c, 0);
  widths[widths.length - 1] += diff;
  const fs_ = b.small ? 16 : 18;
  const cell = (txt, i, head) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "DCE6F2" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: runs(String(txt ?? ""), { size: fs_, bold: head || undefined }) })],
  });
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: b.header.map((h, i) => cell(h, i, true)) }),
      ...b.rows.map(r => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}

const children = [];
for (const b of content.blocks) {
  if (b.t === "title") children.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: runs(b.text) }));
  else if (b.t === "subtitle") children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs(b.text, { size: 21 }) }));
  else if (b.t === "h1") children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.text) }));
  else if (b.t === "h2") children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.text) }));
  else if (b.t === "p") children.push(new Paragraph({ spacing: { after: 100 }, children: runs(b.text) }));
  else if (b.t === "small") children.push(new Paragraph({ spacing: { after: 80 }, children: runs(b.text, { size: 17 }) }));
  else if (b.t === "bullets") for (const it of b.items) children.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 40 }, children: runs(it) }));
  else if (b.t === "table") { children.push(table(b)); children.push(new Paragraph({ spacing: { after: 60 }, children: [] })); }
  else if (b.t === "caption") children.push(new Paragraph({ spacing: { after: 140 }, children: runs(b.text, { italics: true, size: 17 }) }));
  else if (b.t === "img") {
    if (!fs.existsSync(path.resolve(base, b.src))) { children.push(new Paragraph({ children: [new TextRun({ text: "[figure missing: " + b.src + "]", italics: true })] })); continue; }
    const data = fs.readFileSync(path.resolve(base, b.src));
    const wpx = Math.round((b.width || 1.0) * TEXT_W / 15);   // DXA -> px (96 dpi)
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data, transformation: { width: wpx, height: Math.round(wpx * b.ratio) } })] }));
  } else if (b.t === "break") children.push(new Paragraph({ children: [new PageBreak()] }));
  else if (b.t === "code") for (const line of b.lines) children.push(new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: line, font: "Consolas", size: 16 })] }));
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Arial", size: 34, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 22, bold: true, color: "2E5597" }, paragraph: { spacing: { before: 140, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 240 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["AIMLCZG521 Group 128 (V21) - page ", PageNumber.CURRENT], size: 16, color: "666666" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(outFile, buf); console.log("wrote", outFile); });
