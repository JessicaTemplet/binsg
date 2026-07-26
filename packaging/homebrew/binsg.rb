# Homebrew formula for binsg.
#
# PLACEHOLDERS — fill these in after your first tagged release exists:
#   - url: point at the real GitHub tag tarball
#   - sha256: run `shasum -a 256` on that tarball once it exists
#
# Usage once filled in and hosted (e.g. in a `<you>/homebrew-binsg` tap):
#   brew tap <you>/binsg
#   brew install binsg
#
# This builds from source via `cargo install` rather than shipping a
# prebuilt bottle — simplest correct option for a new formula. Once
# there's real install-count history, a bottle build can be added on top
# without changing anything below.
class Binsg < Formula
  desc "A tiny local semantic grep over binary-quantized embeddings"
  homepage "https://github.com/<you>/binsg"
  url "https://github.com/<you>/binsg/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_REAL_SHA256_AFTER_TAGGING_A_RELEASE"
  license "MIT"
  head "https://github.com/<you>/binsg.git", branch: "main"

  depends_on "rust" => :build

  def install
    # This is a workspace; -p binsg builds only the CLI binary, not the
    # library crates (binsg-core, binsg-candle) as separate artifacts.
    system "cargo", "install", *std_cargo_args(path: "crates/binsg-cli")
  end

  test do
    # `binsg` with no subcommand should at least exit cleanly on --help
    # rather than crash; a real functional test needs a model download,
    # which isn't appropriate for `brew test`.
    system "#{bin}/binsg", "--help"
  end
end
