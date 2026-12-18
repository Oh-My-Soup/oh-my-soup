{
  pkgs,
  bun,
  bun2nix,
  rustToolchain,
}:
let
  inherit (pkgs) lib;
  linuxLibraries = with pkgs; [
    libpulseaudio
    pipewire
    stdenv.cc.cc.lib
    zlib
  ];
  # Bazel's autodetected host C toolchain links with lld when it exists
  # (gold or bfd otherwise, which reject //crates/natives' export map).
  linuxTools = with pkgs; [ lld ];
in
pkgs.mkShell (
  {
    name = "oms-dev";

    packages =
      [ bun bun2nix rustToolchain ]
      ++ (with pkgs; [
        cargo-nextest
        rustPlatform.bindgenHook
        nixfmt
        typescript-language-server

        python312
        python312Packages.pip
        uv
        basedpyright

        bash
        cacert
        curl
        fd
        git
        imagemagick
        openssh
        ripgrep
        sqlite
        unzip

        cmake
        ninja
        pkg-config
        zig

        cairo
        giflib
        libjpeg
        librsvg
        openssl
        pango
        pcre2
        zlib
      ])
      ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux (linuxLibraries ++ linuxTools);

    PCRE2_SYS_STATIC = "1";
    RUST_SRC_PATH = "${rustToolchain}/lib/rustlib/src/rust/library";
  }
  // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
    LD_LIBRARY_PATH = lib.makeLibraryPath linuxLibraries;
  }
)
