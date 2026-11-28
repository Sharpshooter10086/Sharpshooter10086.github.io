const posts = JSON.parse(document.querySelector('#search-index').textContent);
const query = document.querySelector('#query');
const status = document.querySelector('#search-status');
const results = document.querySelector('#search-results');
const normalize = (text) => text.normalize('NFKC').toLowerCase();
const index = posts.map((post) => ({ ...post, text: normalize(post.text) }));

function renderResults() {
  const terms = normalize(query.value).trim().split(/\s+/).filter(Boolean);
  results.replaceChildren();
  if (!terms.length) {
    status.textContent = '输入关键词可搜索标题、主题和正文。';
    return;
  }
  const matches = index.filter((post) => terms.every((term) => post.text.includes(term)));
  status.textContent = matches.length ? `找到 ${matches.length} 篇文章` : '没找到相关文章。';

  for (const post of matches) {
    const article = document.createElement('article');
    article.className = 'post-item';
    article.lang = post.lang;
    const heading = document.createElement('h2');
    heading.className = 'search-result-title';
    const link = document.createElement('a');
    link.href = post.url;
    link.textContent = post.title;
    const description = document.createElement('p');
    description.textContent = post.description;
    heading.append(link);
    article.append(heading, description);
    results.append(article);
  }
}

query.addEventListener('input', renderResults);
window.addEventListener('pageshow', renderResults);
