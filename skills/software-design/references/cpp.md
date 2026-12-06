# C++

C++ idioms for the design rules. For CUDA code, also read [cuda.md](cuda.md).

## Follow the repository first

C++ codebases differ more than most in standard, build system, error style and
tooling, and a change that imports a foreign style adds a second convention
(rule 8) instead of fitting the design (rule 11). Before writing code, find and
follow the repository's own choices:

- **Rules.** Its own skill, `CLAUDE.md`, `CONTRIBUTING`, style guide and
  review comments win over this file.
- **Toolchain.** The language standard and compilers in the build files
  (`CMAKE_CXX_STANDARD`, `-std=`, Bazel or Meson options), and the warning
  flags. Do not use a feature newer than the standard it builds with.
- **Tooling.** `.clang-format`, `.clang-tidy`, sanitizer and CI jobs. Run them
  rather than reformatting by hand, and keep the code clean under them.
- **Conventions.** How existing code reports errors (exceptions, status codes,
  `std::expected`, an in-house `Status`), owns resources, names things, lays out
  headers, and tests (GoogleTest, Catch2, doctest). Copy the closest existing
  module, and reuse its helpers and macros instead of writing new ones.

The idioms below are defaults for what the repository leaves open. Where they
conflict with an established convention, follow the convention; if that
convention violates a design rule, do not extend it (rule 11): note it in the
`Design` section and propose the change separately.

## Declaring and enforcing a public interface

- A library's public interface is the headers it installs or exposes (in CMake,
  `target_include_directories(... PUBLIC ...)`). Keep implementation headers in
  a private include directory, file-local helpers in an anonymous namespace,
  and template internals in a `detail` namespace. Use pimpl only for a
  published class whose layout must stay stable.
- With C++20 modules, the module interface unit is the surface: export only the
  declared interface and keep the rest in implementation units.
- Build targets are the dependency graph, and public versus private dependencies
  (`PUBLIC` / `PRIVATE` in `target_link_libraries`, `deps` versus
  `implementation_deps` in Bazel) say whether a dependency leaks into the
  interface. Default to private. Build systems do not reject every cycle, so
  check allowed edges with whatever the repository uses, or propose a CI check
  (a script over `cmake --graphviz`, include-what-you-use to keep header edges explicit so the
  check sees them).

## Size cues

A size limit is a cue to ask rule 5, not a reason to split. Use the limits in
the repository's `.clang-tidy` (`readability-function-size`,
`readability-function-cognitive-complexity`); if it has none, propose them
there, so the numbers live in one place.

## Idioms

- **Types first.** See [types-and-data.md](types-and-data.md).
  - *Valid by construction.* Make the constructor private and give the type a
    static factory returning the repository's result type (`std::expected`
    in C++23, an in-house `StatusOr`, or a throwing factory in an
    exception-based codebase), so code outside the class cannot build an
    invalid value. A proof value is such a type whose only producer is the
    checking function (a `friend`, or a private constructor plus a passkey).
  - *Closed unions.* Model a lifecycle as a `std::variant` of one struct per
    state, each carrying only that state's data. Visit it with an overload
    set that has no generic `auto` catch-all, so a new alternative fails to
    compile at every site.
  - *Identifiers.* A strong type (`struct CommitId { std::string value; };`
    with an `explicit` constructor, or the repository's strong-typedef helper),
    not a `using` alias and not a bare `std::string`, so the compiler rejects a
    digest where a commit is expected.
  - *Consuming transitions.* Make a token or finished state move-only, give the
    transition an `&&`-qualified member function, and turn on
    `bugprone-use-after-move`, so a used value cannot be reused unnoticed.
- **Closed sets.** `enum class`, switched without a `default` under
  `-Werror=switch`, so an unhandled enumerator fails the build (or
  `-Wswitch-enum` where a `default` is required). When parsing
  external input (JSON, YAML, CLI), reject unknown keys explicitly; most C++
  parsers accept them silently.
- **Errors.** Use the repository's one convention and do not mix styles across
  a boundary. Errors are typed and name the offending key or path. Never let an
  exception cross a C, CUDA or callback boundary; translate it at the edge.
  Destructors and move operations are `noexcept`.
- **Ownership in signatures.** `std::unique_ptr<T>` by value transfers
  ownership; `T&` or `const T&` borrows; `std::span` and `std::string_view`
  are views that must not outlive the call. A raw pointer is never owning.
- **Resources.** RAII ties cleanup to scope on every exit path, including
  exceptions. Wrap each C handle (file descriptor, `mmap`, socket) in a
  move-only type or a `std::unique_ptr` with a custom deleter, reusing the
  repository's wrappers where they exist, and follow the rule of zero, or of
  five when the class owns the handle directly. A destructor cannot report
  failure, so give a resource with a failing cleanup an explicit `close()` that
  returns the error, and let the destructor only release what is left.
  Destructors of local objects do not run on a signal, `std::abort`,
  `std::quick_exit` or `std::exit`: a signal handler sets a
  flag, and the owner unwinds normally. Use `std::jthread` with
  `std::stop_token` (or the repository's equivalent) for cancellable threads.
- **I/O.** Declare small role-named interfaces (an abstract class with a
  virtual destructor, or a concept when the implementation is fixed at compile
  time), inject them into the shell, and ship a fake and a shared contract
  test with each, in the repository's test framework (in GoogleTest, a typed
  or value-parameterized suite run against every implementation). See
  [functional-core.md](functional-core.md).
- **Unsafe code.** Confine `reinterpret_cast`, manual lifetime management and
  pointer arithmetic to one small module with a safe interface, and write the
  invariant it relies on next to each use. Run the code under
  AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer, through the
  repository's sanitizer builds where it has them.
