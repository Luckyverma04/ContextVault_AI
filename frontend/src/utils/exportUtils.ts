import type { Source, StudyKit } from '../api/client';

export function sanitizeFilename(title: string, ext: string): string {
  const stem = (title || 'study_kit')
    .trim()
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^[._]+|[._]+$/g, '')
    .slice(0, 80) || 'study_kit';
  const cleanExt = ext.replace(/^\.+/, '').toLowerCase();
  return `${stem}.${cleanExt}`;
}

function formatCitationRef(citation?: Source | null): string {
  if (!citation) return '';
  const parts = [citation.title, citation.locator_label].filter(Boolean);
  const label = parts.join(' · ');
  if (citation.ref && label) return `[${citation.ref}] (${label})`;
  if (label) return `(${label})`;
  return citation.ref ? `[${citation.ref}]` : '';
}

export function buildStudyKitMarkdown(title: string, kit: StudyKit): string {
  const lines: string[] = [`# ${title} — Study & Interview Prep Guide`, ''];

  if (kit.summary.overview.trim()) {
    lines.push('## Concept Summary', '', kit.summary.overview.trim(), '');
  }

  if (kit.summary.key_takeaways.length > 0) {
    lines.push('## Key Takeaways', '');
    for (const point of kit.summary.key_takeaways) {
      lines.push(`- ${point}`);
    }
    lines.push('');
  }

  if (kit.summary.highlights.length > 0) {
    lines.push('## Formulas, Architecture & Highlights', '');
    for (const item of kit.summary.highlights) {
      lines.push(`- ${item}`);
    }
    lines.push('');
  }

  if (kit.summary.definitions.length > 0) {
    lines.push('## Core Definitions', '');
    for (const def of kit.summary.definitions) {
      const refStr = formatCitationRef(def.citation);
      lines.push(`- **${def.term}**: ${def.definition}${refStr ? ` *${refStr}*` : ''}`);
    }
    lines.push('');
  }

  if (kit.mcqs.length > 0) {
    lines.push('## Multiple-Choice Practice Quiz', '');
    const answerKey: string[] = [];
    kit.mcqs.forEach((mcq, idx) => {
      const num = idx + 1;
      lines.push(`### Q${num}. (${mcq.difficulty}) ${mcq.question}`);
      mcq.options.forEach((opt, optIdx) => {
        lines.push(`- **${String.fromCharCode(65 + optIdx)}.** ${opt}`);
      });
      lines.push('');
      const letter = String.fromCharCode(65 + Math.max(0, Math.min(mcq.options.length - 1, mcq.correct_index)));
      const refStr = formatCitationRef(mcq.citation);
      answerKey.push(`${num}. **${letter}** — ${mcq.explanation}${refStr ? ` *${refStr}*` : ''}`);
    });
    lines.push('### Answer Key & Explanations', '', ...answerKey, '');
  }

  if (kit.viva_questions.length > 0) {
    lines.push('## Viva & Interview Questions', '');
    kit.viva_questions.forEach((item, idx) => {
      const refStr = formatCitationRef(item.citation);
      lines.push(`### Viva Q${idx + 1} [${item.difficulty} · ${item.category}]`);
      lines.push(`**Question:** ${item.question}`, '');
      lines.push(`**Model Answer:** ${item.model_answer}${refStr ? ` *${refStr}*` : ''}`, '');
    });
  }

  return `${lines.join('\n').trim()}\n`;
}

function escapeCsvCell(value: string): string {
  let normalized = value.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  if (/^[=+@-]/.test(normalized.trimStart())) normalized = "'" + normalized;
  if (/[",\n]/.test(normalized)) {
    return `"${normalized.replace(/"/g, '""')}"`;
  }
  return normalized;
}

export function buildAnkiCsv(title: string, kit: StudyKit): string {
  const rows: string[] = ['Front,Back,Tags'];
  const deckTag = (title || 'contextvault')
    .trim()
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase() || 'contextvault';

  for (const card of kit.flashcards) {
    const front = card.front.trim();
    const rawBack = card.back.trim();
    if (!front || !rawBack) continue;
    const citeStr = formatCitationRef(card.citation);
    const back = citeStr ? `${rawBack}\n\nSource: ${citeStr}` : rawBack;
    const cardTag = (card.tag || 'concept')
      .trim()
      .replace(/[^A-Za-z0-9_-]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .toLowerCase();
    const tags = [deckTag, cardTag].filter(Boolean).join(' ');
    rows.push([escapeCsvCell(front), escapeCsvCell(back), escapeCsvCell(tags)].join(','));
  }
  return `\uFEFF${rows.join('\n')}\n`;
}

export function triggerDownload(content: string | Blob, filename: string, mimeType: string) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
