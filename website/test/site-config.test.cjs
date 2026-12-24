/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');

const websiteDir = path.resolve(__dirname, '..');

function siteUrl(internal) {
  const env = {...process.env, NODE_ENV: 'production'};
  delete env.FB_INTERNAL;
  if (internal) {
    env.FB_INTERNAL = '1';
  }
  return execFileSync(process.execPath, ['-p', 'require("./docusaurus.config.js").url'], {
    cwd: websiteDir,
    encoding: 'utf8',
    env,
  }).trim();
}

test('the public site uses the GitHub Pages domain as its canonical URL', () => {
  const domain = readFileSync(path.join(websiteDir, 'static', 'CNAME'), 'utf8').trim();
  assert.equal(siteUrl(false), `https://${domain}`);
});

test('the internal site keeps its canonical URL', () => {
  assert.equal(siteUrl(true), 'https://internalfb.com');
});
