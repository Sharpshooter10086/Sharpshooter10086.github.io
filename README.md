# Sharpshooter

一个用 Markdown 写作的个人博客。首页使用了你提供的插画。站点包含文章目录、归档、主题、全文搜索和 RSS。

## 本地预览

直接用浏览器打开 `dist/index.html`。修改文章或样式后，在项目目录运行 `node build.mjs` 重新生成网站。需要 Node.js 22 或更新版本。也可运行 `python3 -m http.server 4173 --bind 127.0.0.1 --directory dist`，然后访问 [本地预览](http://127.0.0.1:4173/)。

## 写新文章

在已连接的 Obsidian 写作目录里，新建 Markdown 笔记即可。文件名可以用中文，文件名会用作默认标题。要暂存文章，可以在笔记属性中设置 `draft: true`。图片请放在同一个写作目录或其子目录下。

在笔记顶部的「属性」里添加或编辑 `tags`，然后点「发布到博客」。可以填写多个标签，留空时博客会省略标签。

公式沿用 Obsidian 的写法，行内用 `$...$`，独立公式用 `$$...$$`。

在 `posts/` 里新建 Markdown 文件，例如 `my-first-post.md`。用小写英文字母、数字和连字符命名，文件名会成为文章网址的一部分。把下面的内容粘贴进去并替换示例正文。

```markdown
---
title: 我的第一篇博客
date: 2026-11-28
description: 一两句话介绍文章。
tags: 强化学习, 大模型后训练
lang: zh-CN
---

正文从这里开始。

## 第一节

写下你的思路、实验或发现。
```

文章默认使用简体中文，可以省略 `lang`。写英文文章时可加上 `lang: en`。使用二级、三级标题可以自动生成文章目录。加上 `draft: true` 会让文章保持草稿状态，包括从归档、搜索和 RSS 中隐藏。站名、描述和站点地址在 `site.json`，封面图片在 `assets/study.webp`。

## 发布到 GitHub Pages

此仓库的发布源是 GitHub Actions。把文章提交到 `main` 分支后，**Publish blog** 工作流会自动构建并发布网站。也可以在仓库的 **Actions → Publish blog** 手动运行。`dist/` 由工作流生成。

网站地址为 [sharpshooter10086.github.io](https://sharpshooter10086.github.io/)。
