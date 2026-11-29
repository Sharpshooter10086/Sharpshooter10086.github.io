import { createHash } from 'node:crypto';
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Marked } from './vendor/marked.mjs';
import markedKatex from './vendor/marked-katex-extension.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));
const output = path.join(root, 'dist');
const stylesheet = 'assets/site.css';
const stylesheetVersion = createHash('sha256')
  .update(readFileSync(path.join(root, stylesheet)))
  .digest('hex').slice(0, 12);
const site = JSON.parse(readFileSync(path.join(root, 'site.json'), 'utf8'));
const siteUrl = (process.env.SITE_URL || site.url).replace(/\/$/, '');
const dateFormat = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeZone: 'UTC' });
const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);

function headingLabel(tokens, parser) {
  return tokens.map((token) => {
    if (token.type === 'inlineKatex') return parser.parseInline([token]);
    if (token.tokens) return headingLabel(token.tokens, parser);
    return escape(parser.parseInline([token], parser.textRenderer));
  }).join('');
}

function readPost(file) {
  const source = readFileSync(path.join(root, 'posts', file), 'utf8').replace(/\r\n/g, '\n');
  const parts = source.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
  if (!parts) throw new Error(`${file} needs a metadata block between lines of ---.`);
  const fields = Object.fromEntries(parts[1].split('\n').filter((line) => line.trim()).map((line) => {
    const separator = line.indexOf(':');
    if (separator < 1) throw new Error(`Invalid metadata in ${file}: ${line}`);
    return [line.slice(0, separator).trim(), line.slice(separator + 1).trim()];
  }));
  const { title, date, description, lang = 'zh-CN' } = fields;
  const tags = [...new Set((fields.tags || '').split(',').map((tag) => tag.trim()).filter(Boolean))];
  const published = new Date(`${date}T00:00:00Z`);
  if (!title || !description || !/^\d{4}-\d{2}-\d{2}$/.test(date)
      || Number.isNaN(+published) || published.toISOString().slice(0, 10) !== date) {
    throw new Error(`${file} needs a title, description, and a valid YYYY-MM-DD date.`);
  }
  const slug = path.basename(file, '.md');
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) throw new Error(`Invalid post filename: ${file}`);
  const body = parts[2].trim();
  const headings = [];
  const markdown = new Marked({
    renderer: {
      heading({ tokens, depth }) {
        const label = headingLabel(tokens, this.parser);
        const id = `section-${headings.length + 1}`;
        headings.push({ id, label, depth });
        return `<h${depth} id="${id}">${this.parser.parseInline(tokens)}</h${depth}>\n`;
      },
    },
  }).use(markedKatex({ nonStandard: true, throwOnError: false, strict: 'ignore' }));
  const html = markdown.parse(body);
  const han = /\p{Script=Han}/gu;
  const words = (body.replace(han, ' ').match(/[\p{L}\p{N}]+/gu) || []).length;
  const hanCount = (body.match(han) || []).length;
  const minutes = Math.max(1, Math.ceil(words / 220 + hanCount / 400));
  return {
    title, date, published, description, lang, slug, body, html, headings, minutes,
    math: html.includes('class="katex'),
    draft: fields.draft === 'true',
    tags,
  };
}

const posts = readdirSync(path.join(root, 'posts'), { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile() && entry.name.endsWith('.md'))
  .map((entry) => path.relative(path.join(root, 'posts'), path.join(entry.parentPath, entry.name)))
  .map(readPost)
  .filter((post) => !post.draft)
  .sort((first, second) => second.date.localeCompare(first.date) || first.slug.localeCompare(second.slug));

if (new Set(posts.map((post) => post.slug)).size !== posts.length) {
  throw new Error('Post filenames must be unique across the posts directory.');
}

const topics = [...new Set(posts.flatMap((post) => post.tags))].sort((a, b) => a.localeCompare(b));
const articlePath = (post) => `writing/${post.slug}/index.html`;
const topicPath = (topic) => `topics/${Buffer.from(topic).toString('base64url')}/index.html`;
const absolute = (file) => `${siteUrl}/${file === 'index.html' ? '' : file.replace(/\/index\.html$/, '/')}`;
const stamp = (post) => `<time datetime="${post.date}">${dateFormat.format(post.published)}</time>`;

function layout(file, { title, description = site.description, current, content, search = false, math = false }) {
  const href = (target) => path.posix.relative(path.posix.dirname(file), target);
  const nav = [
    ['文章', 'index.html', 'writing'],
    ['归档', 'archive/index.html', 'archive'],
    ['关于', 'about/index.html', 'about'],
  ];
  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="${escape(description)}">
  <meta name="theme-color" content="#fbf8f2">
  <title>${escape(title ? `${title} · ${site.name}` : site.name)}</title>
  ${file === '404.html' && process.env.SITE_URL ? `<base href="${escape(absolute('index.html'))}">` : ''}
  <link rel="canonical" href="${escape(absolute(file))}">
  <link rel="alternate" type="application/rss+xml" title="${escape(site.name)} RSS" href="${href('feed.xml')}">
  <link rel="icon" href="${href('assets/favicon.png')}" type="image/png">
  ${math ? `<link rel="stylesheet" href="${href('assets/katex/katex.min.css')}">` : ''}
  <link rel="stylesheet" href="${href(stylesheet)}?v=${stylesheetVersion}">
  ${search ? `<script src="${href('assets/search.js')}" defer></script>` : ''}
</head>
<body>
  <a class="skip" href="#main">跳转到正文</a>
  <header class="site-header">
    <div class="site-frame header-inner">
      <a class="brand" href="${href('index.html')}"><span class="brand-mark" aria-hidden="true">✦</span>${escape(site.name)}</a>
      <nav aria-label="主导航">
        ${nav.map(([label, target, key]) => `<a href="${href(target)}"${current === key ? ' aria-current="page"' : ''}>${label}</a>`).join('\n        ')}
        <a class="search-link" href="${href('search/index.html')}" aria-label="搜索"${current === 'search' ? ' aria-current="page"' : ''}>
          <span class="search-icon" aria-hidden="true"></span><span class="search-label">搜索</span>
        </a>
      </nav>
    </div>
  </header>
  <main id="main">${content(href)}</main>
  <footer class="site-footer">
    <div class="site-frame footer-inner">
      <span>${escape(site.name)}</span>
      <a href="${href('feed.xml')}">RSS 订阅 <span aria-hidden="true">↗</span></a>
    </div>
  </footer>
</body>
</html>
`;
}

function writePage(file, options) {
  const destination = path.join(output, file);
  mkdirSync(path.dirname(destination), { recursive: true });
  writeFileSync(destination, layout(file, options));
}

function postList(entries, href) {
  return `<div class="post-list">${entries.map((post) => `
    <article class="post-item">
      <div class="post-meta">${stamp(post)}<span aria-hidden="true">·</span><span>${post.minutes} 分钟阅读</span></div>
      <h3 lang="${escape(post.lang)}"><a href="${href(articlePath(post))}">${escape(post.title)}<span class="post-arrow" aria-hidden="true">↗</span></a></h3>
      <p lang="${escape(post.lang)}">${escape(post.description)}</p>
    </article>`).join('')}</div>`;
}

function topicLinks(items, href) {
  return `<ul class="topic-list">${items.map((topic) => `<li><a href="${href(topicPath(topic))}">${escape(topic)}</a></li>`).join('')}</ul>`;
}

function intro(title) {
  return `<header class="page-intro"><h1>${escape(title)}</h1></header>`;
}

function emptyState(message) {
  return `<div class="empty-state"><span class="paper-icon" aria-hidden="true"></span><p>${escape(message)}</p></div>`;
}

rmSync(output, { recursive: true, force: true });
mkdirSync(output, { recursive: true });
cpSync(path.join(root, 'assets'), path.join(output, 'assets'), { recursive: true });

writePage('index.html', {
  current: 'writing',
  content: (href) => `
    <div class="site-frame">
      <section class="hero" aria-labelledby="hero-title">
        <div class="hero-content">
          <h1 id="hero-title">${escape(site.name)}<span>.</span></h1>
          <p>${escape(site.description)}</p>
          ${posts.length ? '<a class="hero-button" href="#writing">浏览文章 <span aria-hidden="true">↓</span></a>' : `<a class="hero-button" href="${href('about/index.html')}">关于博客 <span aria-hidden="true">↗</span></a>`}
        </div>
        <div class="hero-art" aria-hidden="true"></div>
      </section>
      <div class="home-columns${topics.length ? ' has-topics' : ''}" id="writing">
        <section class="writing" aria-labelledby="writing-title">
          <div class="section-heading">
            <h2 id="writing-title">最新文章</h2>
            ${posts.length ? `<a href="${href('archive/index.html')}">查看归档 <span aria-hidden="true">↗</span></a>` : ''}
          </div>
          ${posts.length ? postList(posts.slice(0, 5), href) : emptyState('首篇文章发布后会出现在这里。')}
        </section>
        ${topics.length ? `<aside class="topics" aria-labelledby="topics-title">
          <h2 id="topics-title">主题</h2>
          ${topicLinks(topics, href)}
        </aside>` : ''}
      </div>
    </div>`,
});

writePage('archive/index.html', {
  title: '归档', current: 'archive',
  content: (href) => `<div class="reading-frame">
    ${intro('归档')}
    ${posts.length ? [...new Set(posts.map((post) => post.date.slice(0, 4)))].map((year) => `
      <section class="archive-year"><h2>${year}</h2>${postList(posts.filter((post) => post.date.startsWith(year)), href)}</section>
    `).join('') : emptyState('文章发布后会按年份归档。')}
  </div>`,
});

for (const topic of topics) {
  writePage(topicPath(topic), {
    title: topic,
    content: (href) => `<div class="reading-frame">
      <a class="back-link" href="${href('index.html')}#writing">← 返回文章列表</a>
      ${intro(topic)}
      <section aria-label="${escape(topic)}相关文章"><h2 class="sr-only">文章</h2>${postList(posts.filter((post) => post.tags.includes(topic)), href)}</section>
    </div>`,
  });
}

writePage('about/index.html', {
  title: '关于', current: 'about',
  content: () => `<div class="reading-frame">
    ${intro(`关于 ${site.name}`)}
    <div class="prose about-copy">
      <p>我是 ${escape(site.name)}。我在这里记录读过的论文、做过的实验，以及做项目时遇到的问题。</p>
    </div>
  </div>`,
});

writePage('search/index.html', {
  title: '搜索', current: 'search', search: posts.length > 0,
  content: (href) => {
    if (!posts.length) return `<div class="reading-frame">${intro('搜索')}${emptyState('文章发布后，就可以在这里按关键词搜索。')}</div>`;
    const index = posts.map((post) => ({
      title: post.title, url: href(articlePath(post)), description: post.description, lang: post.lang,
      text: `${post.title} ${post.description} ${post.tags.join(' ')} ${post.body}`,
    }));
    return `<div class="reading-frame">
      ${intro('搜索')}
      <label class="search-field"><span class="search-icon" aria-hidden="true"></span>
        <span class="sr-only">搜索文章</span><input type="search" id="query" placeholder="搜索文章…" autocomplete="off">
      </label>
      <script id="search-index" type="application/json">${JSON.stringify(index).replace(/</g, '\\u003c')}</script>
      <p id="search-status" class="search-status" role="status">输入关键词可搜索标题、主题和正文。</p>
      <div id="search-results" class="post-list"></div>
      <noscript><p>搜索功能需要 JavaScript。 <a href="${href('archive/index.html')}">浏览归档</a>.</p></noscript>
    </div>`;
  },
});

for (const post of posts) {
  const sections = post.headings.filter(({ depth }) => depth === 2 || depth === 3);
  writePage(articlePath(post), {
    title: post.title, description: post.description, math: post.math,
    content: (href) => `<article class="reading-frame">
      <a class="back-link" href="${href('index.html')}#writing">← 返回文章列表</a>
      <div lang="${escape(post.lang)}">
        <header class="page-intro article-intro">
          <div class="post-meta">${stamp(post)}<span aria-hidden="true">·</span><span>${post.minutes} 分钟阅读</span></div>
          <h1>${escape(post.title)}</h1>
          <p>${escape(post.description)}</p>
        </header>
        ${sections.length ? `<nav class="toc" aria-label="文章目录"><h2>目录</h2><ul>${sections.map(({ id, label, depth }) => `<li class="toc-level-${depth}"><a href="#${id}">${label}</a></li>`).join('')}</ul></nav>` : ''}
        <div class="prose">${post.html}</div>
      </div>
      ${post.tags.length ? `<div class="article-topics">${topicLinks(post.tags, href)}</div>` : ''}
    </article>`,
  });
}

writePage('404.html', {
  title: '页面未找到',
  content: (href) => `<div class="reading-frame">${intro('页面未找到')}<a class="back-link" href="${href('index.html')}">← 返回首页</a></div>`,
});

writeFileSync(path.join(output, 'feed.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>${escape(site.name)}</title>
    <link>${escape(absolute('index.html'))}</link>
    <description>${escape(site.description)}</description>
    <language>zh-CN</language>
    <atom:link href="${escape(absolute('feed.xml'))}" rel="self" type="application/rss+xml"/>
    ${posts.map((post) => `<item>
      <title>${escape(post.title)}</title>
      <link>${escape(absolute(articlePath(post)))}</link>
      <guid isPermaLink="true">${escape(absolute(articlePath(post)))}</guid>
      <pubDate>${post.published.toUTCString()}</pubDate>
      <description>${escape(post.description)}</description>
    </item>`).join('\n    ')}
  </channel>
</rss>
`);

console.log(`Built ${posts.length} posts in dist/.`);
