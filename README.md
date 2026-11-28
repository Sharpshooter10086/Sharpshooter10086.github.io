# Sharpshooter

一个用 Markdown 写作的个人博客。首页使用了你提供的插画。站点包含文章目录、归档、主题、全文搜索和 RSS。

## 本地预览

直接用浏览器打开 `dist/index.html`。修改文章或样式后，在项目目录运行 `node build.mjs` 重新生成网站。需要 Node.js 22 或更新版本。也可运行 `python3 -m http.server 4173 --bind 127.0.0.1 --directory dist`，然后访问 [本地预览](http://127.0.0.1:4173/)。

## 写新文章

在 `posts/` 里新建 Markdown 文件，例如 `my-first-post.md`。用小写英文字母、数字和连字符命名，文件名会成为文章网址的一部分。把下面的内容粘贴进去并替换示例正文。

```markdown
---
title: 我的第一篇博客
date: 2026-11-28
description: 一两句话介绍文章。
tags: 笔记, AI
lang: zh-CN
---

正文从这里开始。

## 第一节

写下你的思路、实验或发现。
```

文章默认使用简体中文，可以省略 `lang`。写英文文章时可加上 `lang: en`。使用二级、三级标题可以自动生成文章目录。加上 `draft: true` 会让文章保持草稿状态，包括从归档、搜索和 RSS 中隐藏。站名、描述和站点地址在 `site.json`，封面图片在 `assets/study.webp`。

## 发布到 GitHub Pages

1. 用 `Sharpshooter10086` 登录 GitHub，创建公开仓库 `Sharpshooter10086.github.io`。
2. 把此目录的源码提交到仓库的 `main` 分支，包括隐藏的 `.github/` 目录。`dist/` 由构建自动生成。
3. 在仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**，然后在 **Actions → Publish blog** 点击 **Run workflow**。之后推送到 `main` 会自动更新网站。

默认地址为 [sharpshooter10086.github.io](https://sharpshooter10086.github.io/)。
