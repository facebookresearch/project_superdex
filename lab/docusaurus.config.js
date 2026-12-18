/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* eslint-disable */

const fs = require('fs');
const path = require('path');

const lightCodeTheme = {
  plain: {
    backgroundColor: '#f6f8fa',
    color: '#1f2328',
  },
  styles: [
    {
      types: ['comment', 'prolog', 'doctype', 'cdata'],
      style: {color: '#57606a', fontStyle: 'italic'},
    },
    {
      types: ['punctuation', 'operator'],
      style: {color: '#1f2328'},
    },
    {
      types: ['property', 'boolean', 'number', 'constant', 'symbol'],
      style: {color: '#0550ae'},
    },
    {
      types: ['selector', 'attr-name', 'string', 'char', 'builtin'],
      style: {color: '#0a3069'},
    },
    {
      types: ['atrule', 'attr-value', 'keyword', 'deleted'],
      style: {color: '#cf222e'},
    },
    {
      types: ['function', 'class-name', 'tag'],
      style: {color: '#8250df'},
    },
    {
      types: ['regex', 'important', 'variable'],
      style: {color: '#0550ae'},
    },
    {
      types: ['inserted'],
      style: {color: '#116329'},
    },
  ],
};
const darkCodeTheme = {
  plain: {
    backgroundColor: '#0d1117',
    color: '#e6edf3',
  },
  styles: [
    {
      types: ['comment', 'prolog', 'doctype', 'cdata'],
      style: {color: '#8b949e'},
    },
    {
      types: ['punctuation', 'operator'],
      style: {color: '#e6edf3'},
    },
    {
      types: ['property', 'boolean', 'number', 'constant', 'symbol'],
      style: {color: '#79c0ff'},
    },
    {
      types: ['number', 'boolean', 'null'],
      languages: ['json', 'webmanifest'],
      style: {color: '#ffa657'},
    },
    {
      types: ['selector', 'attr-name', 'string', 'char', 'builtin'],
      style: {color: '#a5d6ff'},
    },
    {
      types: ['atrule', 'attr-value', 'keyword', 'deleted'],
      style: {color: '#ff7b72'},
    },
    {
      types: ['function', 'class-name', 'tag'],
      style: {color: '#d2a8ff'},
    },
    {
      types: ['regex', 'important', 'variable'],
      style: {color: '#ffa657'},
    },
    {
      types: ['inserted'],
      style: {color: '#7ee787'},
    },
  ],
};

const isPublicBuild = process.env.SUPERDEX_PUBLIC_BUILD === '1';
const docusaurusSubcommand = process.argv
  .slice(2)
  .find(argument => !argument.startsWith('-'));

function readLocalDocsVersions() {
  const versionsPath = path.join(__dirname, 'versions.json');
  if (!fs.existsSync(versionsPath)) {
    return [];
  }
  const versions = JSON.parse(fs.readFileSync(versionsPath, 'utf8'));
  if (
    !Array.isArray(versions) ||
    versions.some(version => typeof version !== 'string')
  ) {
    throw new Error(`Invalid documentation versions file: ${versionsPath}`);
  }
  return versions;
}

function localDocsReleaseConfig() {
  const availableVersions = readLocalDocsVersions();
  const versions = {
    current: {
      label: availableVersions.length > 0 ? 'Latest (main)' : 'Latest',
      path: '',
      banner: 'none',
      badge: false,
    },
  };
  for (const version of availableVersions) {
    versions[version] = {
      label: `v${version}`,
      path: version,
      banner: 'none',
      badge: false,
    };
  }
  return {
    release: null,
    docsOptions: {
      includeCurrentVersion: true,
      lastVersion: 'current',
      ...(availableVersions.length === 0
        ? {onlyIncludeVersions: ['current']}
        : {}),
      versions,
    },
    navbarItems:
      availableVersions.length > 0
        ? [{type: 'docsVersionDropdown', position: 'left'}]
        : [],
  };
}

const docsReleaseConfigPath = process.env.SUPERDEX_DOCS_RELEASE_CONFIG;
if (isPublicBuild && !docsReleaseConfigPath) {
  throw new Error(
    'SUPERDEX_DOCS_RELEASE_CONFIG is required for a public documentation build.',
  );
}
const docsReleaseConfig = docsReleaseConfigPath
  ? require(docsReleaseConfigPath).loadDocsReleaseConfig({
      siteDir: __dirname,
    })
  : localDocsReleaseConfig();
const googleTagId = (process.env.SUPERDEX_GOOGLE_TAG_ID || '').trim();

// A public build must run from the OSS export, where ShipIt has already stripped
// every internal/ directory. Only `build` and `deploy` emit output; `start` is
// exempt so the README's public-URL preview still works.
if (
  isPublicBuild &&
  (docusaurusSubcommand === 'build' || docusaurusSubcommand === 'deploy')
) {
  // ShipIt strips any `internal/` directory on export (see ci/project_superdex.cconf:
  // `@(^|.*/)internal/.*@`). If one is still present, the build is running against an
  // un-exported tree and would publish internal content: pages under docs/internal/ (and
  // their raw markdown under _src/internal/), or internal environment renders under
  // static/img/internal/. The internaldocs preset copies docs/ and static/ verbatim, so
  // no docs `exclude` can stop that copy -- refuse instead.
  const forbidden = [
    path.join(__dirname, 'docs', 'internal'),
    path.join(__dirname, 'static', 'img', 'internal'),
    path.join(__dirname, 'internal'),
  ].filter((dir) => fs.existsSync(dir));
  if (forbidden.length > 0) {
    throw new Error(
      'SUPERDEX_PUBLIC_BUILD=1 but internal-only directories are present: ' +
        forbidden.join(', ') +
        '. A public build must run from the exported tree; building here would ' +
        'publish internal pages and/or internal environment renders.',
    );
  }
}
// Internal hosts can play the site's videos, and open the Gallery's
// interactive replays, from a CDN copy named in internal/video_host.json.
// ShipIt strips internal/, so exported and public builds get null: every
// video plays from static/img and the Gallery shows only videos.
const videoHostFile = path.join(__dirname, 'internal', 'video_host.json');
const videoHost =
  !isPublicBuild && fs.existsSync(videoHostFile)
    ? JSON.parse(fs.readFileSync(videoHostFile, 'utf8'))
    : {};
const videoPrefix = videoHost.videoPrefix ?? null;
const interactivePrefix = videoHost.interactivePrefix ?? null;
const publicOrigin = (
  process.env.SUPERDEX_PUBLIC_ORIGIN || 'https://projectsuperdex.com'
).replace(/\/+$/, '');
const publicBasePath = (
  process.env.SUPERDEX_PUBLIC_BASE_URL || '/'
).replace(/^\/+|\/+$/g, '');
const projectBaseUrl = publicBasePath ? `/${publicBasePath}/` : '/';
const siteUrl = isPublicBuild ? publicOrigin : 'https://internalfb.com';
const siteBaseUrl = isPublicBuild ? `${projectBaseUrl}lab/` : '/';
const projectSuperdexUrls = isPublicBuild
  ? {
      landing: `${publicOrigin}${projectBaseUrl}`,
      physics: `${publicOrigin}${projectBaseUrl}physics/`,
      robotics: `${publicOrigin}${projectBaseUrl}robotics/`,
      lab: `${publicOrigin}${projectBaseUrl}lab/`,
      studio: `${publicOrigin}${projectBaseUrl}studio/`,
    }
  : {
      // @oss-disable: landing: 'https://www.internalfb.com/intern/staticdocs/superdex/',
      landing: `${publicOrigin}${projectBaseUrl}`, // @oss-enable
      // @oss-disable: physics: 'https://www.internalfb.com/intern/staticdocs/mochi_physics/',
      physics: `${publicOrigin}${projectBaseUrl}physics/`, // @oss-enable
      // @oss-disable: robotics: 'https://www.internalfb.com/intern/staticdocs/superdex_robotics/',
      robotics: `${publicOrigin}${projectBaseUrl}robotics/`, // @oss-enable
      // @oss-disable: lab: 'https://www.internalfb.com/intern/staticdocs/superdex_lab/',
      lab: `${publicOrigin}${projectBaseUrl}lab/`, // @oss-enable
      // @oss-disable: studio: 'https://www.internalfb.com/intern/staticdocs/superdex_studio/',
      studio: `${publicOrigin}${projectBaseUrl}studio/`, // @oss-enable
    };
// Public builds only read packs from static/replays.
function replayCatalog() {
  const folder = isPublicBuild ? 'replays' : 'img/internal/replays';
  const root = path.join(__dirname, 'static', folder);
  const manifest = path.join(root, 'index.json');
  if (!fs.existsSync(manifest)) return {};

  const index = JSON.parse(fs.readFileSync(manifest, 'utf8'));
  const size = file => fs.statSync(path.join(root, file)).size;
  const shared = size('superdex-embed.js') + size('index.json') +
    size(index.runtime.js) + size(index.runtime.wasm);

  return Object.fromEntries(Object.entries(index.scenes).map(([id, scene]) => {
    const bytes = scene.packs.reduce((sum, key) => sum + size(index.packs[key].file), shared);
    return [id, {
      folder,
      poster: scene.poster,
      duration: scene.duration,
      megabytes: Math.ceil(bytes / 1000000),
      notice: isPublicBuild ? '' : (scene.notice || 'Internal replay'),
    }];
  }));
}

const projectSuperdexUrl = projectSuperdexUrls.landing;

// With JSDoc @type annotations, IDEs can provide config autocompletion
/** @type {import('@docusaurus/types').DocusaurusConfig} */
(module.exports = {
  title: 'SuperDex Lab',
  tagline:
    'Train and evaluate RL policies in SuperDex.',
  url: siteUrl,
  baseUrl: siteBaseUrl,
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  trailingSlash: true,
  favicon: 'img/favicon.png',
  organizationName: 'facebookresearch',
  projectName: 'project_superdex',
  future: {
    experimental_storage: {
      type: 'localStorage',
      namespace: 'project-superdex-docs',
    },
  },
  markdown: {
    format: 'detect',
    hooks: {
      onBrokenMarkdownLinks: 'throw',
    },
  },
  customFields: {
    // `fbRepoName` is only read by the internal code-block frame, which is inert
    // on a public host, so the value is withheld from a public build. The
    // preset's frame *code* still ships; that is preset behaviour this config
    // does not control.
    ...(isPublicBuild ? {} : {fbRepoName: 'fbsource'}),
    ossRepoPath: '.',
    projectSuperdexUrl,
    projectSuperdexUrls,
    labReplays: replayCatalog(),
    docsRelease: docsReleaseConfig.release,
    videoPrefix,
    interactivePrefix,
  },

  presets: [
    [
      'docusaurus-plugin-internaldocs-fb/docusaurus-preset',
      /** @type {import('docusaurus-plugin-internaldocs-fb').PresetOptions} */
      ({
        docs: {
          sidebarPath: require.resolve('./sidebars.js'),
          ...docsReleaseConfig.docsOptions,
        },
        experimentalXRepoSnippets: {
          baseDir: '.',
        },
        // Must exactly match the lowercase Static Docs project key, which is
        // also the hosted URL slug.
        staticDocsProject: 'superdex_lab',
        // Watched-files tracking runs only in the internal build.
        ...(isPublicBuild
          ? {}
          : {trackingFile: 'fbcode/staticdocs/WATCHED_FILES'}),
        blog: false,
        gtag:
          isPublicBuild && googleTagId
            ? {trackingID: googleTagId, anonymizeIP: true}
            : undefined,
        theme: {
          customCss: require.resolve('./src/css/custom.css'),
        },
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      docs: {
        versionPersistence: 'localStorage',
      },
      colorMode: {
        defaultMode: 'light',
        disableSwitch: false,
        respectPrefersColorScheme: false,
      },
      navbar: {
        title: 'SuperDex Lab',
        items: [
          ...docsReleaseConfig.navbarItems,
          {
            type: 'docSidebar',
            sidebarId: 'docsSidebar',
            label: 'Docs',
            position: 'left',
          },
          {
            to: '/gallery',
            label: 'Gallery',
            position: 'left',
          },
          {
            href: projectSuperdexUrl,
            label: 'Project SuperDex',
            position: 'left',
            target: '_blank',
          },
          {
            href: 'https://github.com/facebookresearch/project_superdex',
            label: 'GitHub',
            position: 'right',
            className: 'navbar-github-button',
          },
        ],
      },
      // The footer is a swizzled component (src/theme/Footer) rather than the
      // config-driven default, so there is no `footer` key here.
      prism: {
        theme: lightCodeTheme,
        darkTheme: darkCodeTheme,
      },
    }),
});
