// Run with node demo/test_theme.cjs. No ECG data or browser installation required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const script = read("signal.js");
for (const file of ["viewer.template.html", "../s_preserving/comparison.template.html"]) {
  const init = read(file).match(/<script data-theme-init>([^]*?)<\/script>/)[1];
  for (const blocked of [false, true]) {
    let saved = "light";
    const root = { dataset: {} };
    const media = {
      matches: true,
      addEventListener(type, fn) {
        assert.equal(type, "change");
        this.change = fn;
      },
    };
    const select = {
      get selectedOptions() {
        return [{ text: this.value }];
      },
    };
    const elements = {
      theme: select,
      themeLabel: {},
      themeIcon: {},
      data: { textContent: JSON.stringify({ records: {}, classes: ["N", "S", "V", "F"] }) },
    };
    const env = vm.createContext({
      document: {
        documentElement: root,
        getElementById: (id) => elements[id],
        querySelector: () => ({}),
        querySelectorAll: () => [],
      },
      matchMedia: () => media,
      getComputedStyle: () => ({ getPropertyValue: (key) => root.dataset.theme + key }),
      localStorage: {
        getItem() {
          if (blocked) throw Error("Storage unavailable");
          return saved;
        },
        setItem(_, value) {
          if (blocked) throw Error("Storage unavailable");
          saved = value;
        },
      },
    });
    vm.runInContext(init, env);
    assert.equal(root.dataset.theme, blocked ? "dark" : "light");
    vm.runInContext(
      script +
        "\nsetupTheme(); rec = {}; hideHover = () => {}; let frames = 0; drawAll = () => frames++;",
      env,
    );
    select.value = "system";
    select.onchange();
    assert.equal(root.dataset.theme, "dark");
    media.matches = false;
    media.change();
    assert.equal(vm.runInContext("plotColors.trace", env), "light--trace");
    assert.equal(vm.runInContext("colors.S", env), "light--s");
    select.value = "dark";
    select.onchange();
    media.change();
    assert.equal(root.dataset.theme, "dark");
    assert.equal(vm.runInContext("frames", env), 3);
    assert.equal(vm.runInContext("tints.V", env), "dark--v-bg");
    assert.equal(saved, blocked ? "light" : "dark");
  }
  console.log("PASS", file, "system changes, manual overrides, redraw and storage fallback");
}
