import "@testing-library/jest-dom";
import type { TestingLibraryMatchers } from "@testing-library/jest-dom/matchers";
import { vi } from "vitest";
import "./mocks/resizeObserver";
import "./mocks/tauri";
import "./mocks/dialog";
import "./mocks/fs";
import "./mocks/charts";

// Type the jest-dom matchers (registered at runtime by the
// "@testing-library/jest-dom" import above) on vitest's `expect`.
// jest-dom's own `@testing-library/jest-dom/vitest` typings augment
// `Assertion<T>` with a single type parameter, which does not merge with
// vitest 5's `Assertion<R, T>`; vitest's extension point for custom matchers
// is `Matchers<R, T>`, whose type parameters must be redeclared verbatim
// (hence the unused `T`).
declare module "vitest" {
    // eslint-disable-next-line @typescript-eslint/no-empty-object-type, @typescript-eslint/no-unused-vars
    interface Matchers<R extends void | Promise<void> = void | Promise<void>, T = unknown>
        extends TestingLibraryMatchers<unknown, R> {}
}

// Mock LocalStorage
const localStorageMock = (function () {
    let store: Record<string, string> = {};
    return {
        getItem: function (key: string) {
            return store[key] || null;
        },
        setItem: function (key: string, value: string) {
            store[key] = value.toString();
        },
        clear: function () {
            store = {};
        },
        removeItem: function (key: string) {
            delete store[key];
        }
    };
})();

Object.defineProperty(window, 'localStorage', {
    value: localStorageMock
});

// Mock scrollTo
window.scrollTo = vi.fn();
