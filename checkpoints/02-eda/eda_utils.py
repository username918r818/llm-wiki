"""Small deterministic helpers used by EDA.ipynb; no network during analysis."""
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd


def words(text):
    return re.findall(r"[\w]+(?:[-'][\w]+)*", text, flags=re.UNICODE)


def headings(lines):
    result = []
    for i in range(len(lines) - 1):
        title, underline = lines[i].strip(), lines[i + 1].strip()
        if (title and not title.startswith('..') and len(underline) >= 3
                and len(set(underline)) == 1 and underline[0] in '=-~^"*+#'):
            result.append((i, title))
    return result


def plain_text(raw):
    # Lightweight RST normalisation, not a Sphinx renderer. Preserve prose and code.
    lines = []
    for line in raw.splitlines():
        if re.match(r'^\s*\.\.\s|^\s*:[\w-]+:', line):
            continue
        if re.fullmatch(r'\s*[=~^"*+#-]{3,}\s*', line):
            continue
        line = re.sub(r':\w+:`([^`]+)`', r'\1', line)
        line = re.sub(r'`([^`<>]+)\s*<[^>]+>`_?', r'\1', line)
        line = line.replace('``', '`')
        lines.append(line)
    return '\n'.join(lines).strip()


def load_documents(root):
    manifest = json.loads((root / 'sources/cpython-manifest.json').read_text())
    rows, documents = [], {}
    for item in manifest['documents']:
        path = root / item['local_path']
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != item['sha256']:
            raise ValueError(f'Content hash mismatch: {path}')
        raw = blob.decode('utf-8')
        lines = raw.splitlines()
        text = plain_text(raw)
        titles = headings(lines)
        tokens = words(text)
        indented = sum(bool(re.match(r'^ {3,}\S|^\s*>>>|^\s*\.\.\.', line)) for line in lines)
        alpha = [c for c in text if c.isalpha()]
        row = {**item, 'format': 'rst', 'title': titles[0][1] if titles else None,
               'word_count': len(tokens), 'char_count': len(text), 'line_count': len(lines),
               'heading_count': len(titles), 'unique_word_share': len(set(t.lower() for t in tokens)) / max(len(tokens), 1),
               'indented_line_share': indented / max(len(lines), 1),
               'latin_alpha_share': sum('a' <= c.lower() <= 'z' for c in alpha) / max(len(alpha), 1),
               'cyrillic_chars': sum('\u0400' <= c <= '\u04ff' for c in text),
               'url_count': len(re.findall(r'https?://[^\s<>]+', raw)),
               'include_directives': len(re.findall(r'^\s*\.\.\s+(?:literalinclude|include)::', raw, re.M)),
               'replacement_chars': raw.count('\ufffd'), 'nul_chars': raw.count('\x00'),
               'empty_lines_share': sum(not line.strip() for line in lines) / max(len(lines), 1),
               'normalized_sha256': sha256(' '.join(text.split()).encode()).hexdigest(),
               'created_at': None, 'relevance_labels': None}
        rows.append(row)
        documents[item['doc_id']] = {'raw': raw, 'text': text, 'lines': lines, 'headings': titles}
    return pd.DataFrame(rows), documents


def section_chunks(lines, max_words=240, overlap_words=40):
    """Return exact source-line spans, respecting headings where possible.

    Every content-bearing source line is covered. Long individual lines may exceed max_words;
    adjacent chunks overlap by complete lines, not an exact token count.
    """
    if not 0 <= overlap_words < max_words:
        raise ValueError('Require 0 <= overlap_words < max_words')
    boundaries = sorted(set([0, len(lines)] + [i for i, _ in headings(lines)]))
    spans = []
    for left, right in zip(boundaries, boundaries[1:]):
        start = left
        while start < right:
            end, count = start, 0
            while end < right:
                n = len(words(lines[end]))
                if end > start and count + n > max_words:
                    break
                count += n
                end += 1
            text = '\n'.join(lines[start:end])
            if words(text):
                spans.append((start, end, text))
            if end >= right:
                break
            next_start, overlap = end, 0
            while next_start > start + 1 and overlap < overlap_words:
                next_start -= 1
                overlap += len(words(lines[next_start]))
            start = max(start + 1, next_start)
    return spans


def make_chunks(df, documents, max_words=240, overlap_words=40):
    rows = []
    for doc in df.to_dict('records'):
        doc_id = doc['doc_id']
        lines = documents[doc_id]['lines']
        spans = section_chunks(lines, max_words=max_words, overlap_words=overlap_words)
        covered = set()
        for n, (start, end, text) in enumerate(spans):
            covered.update(range(start, end))
            rows.append({'chunk_id': f'{doc_id}:{n:04d}', 'doc_id': doc_id,
                         'category': doc['category'], 'line_start': start + 1, 'line_end': end,
                         'word_count': len(words(text)), 'text': text,
                         'citation': f"{doc['source_url']}#L{start + 1}-L{end}",
                         'normalized_sha256': sha256(' '.join(text.split()).encode()).hexdigest()})
        content_lines = {i for i, line in enumerate(lines) if words(line)}
        if not content_lines.issubset(covered):
            raise AssertionError(f'Uncovered content: {doc_id}')
    return pd.DataFrame(rows)
