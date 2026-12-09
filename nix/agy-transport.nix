{
  cmake,
  craneLib,
  darwin,
  gitMinimal,
  lib,
  ninja,
  pkg-config,
  rustPlatform,
  source,
  stdenv,
}:
let
  providerSource = source + "/packages/ai/src/providers";
  transportDir = "agy-transport-rs";
  assetDir = "agy-transport";
  manifest = builtins.fromTOML (builtins.readFile (providerSource + "/${transportDir}/Cargo.toml"));
  lockText = builtins.readFile (providerSource + "/${transportDir}/Cargo.lock");
  targetTriple =
    {
      aarch64-darwin = "aarch64-apple-darwin";
      aarch64-linux = "aarch64-unknown-linux-gnu";
      x86_64-darwin = "x86_64-apple-darwin";
      x86_64-linux = "x86_64-unknown-linux-gnu";
    }
    .${stdenv.hostPlatform.system}
      or (throw "Unsupported Antigravity transport platform: ${stdenv.hostPlatform.system}");
in
craneLib.buildPackage {
  pname = "oms-agy-transport";
  inherit (manifest.package) version;
  src = lib.cleanSourceWith {
    src = providerSource;
    name = "oms-agy-transport-source";
    filter =
      path: _type:
      let
        relative = lib.removePrefix "${toString providerSource}/" (toString path);
      in
      builtins.elem relative [
        transportDir
        assetDir
      ]
      || lib.hasPrefix "${transportDir}/" relative
      || lib.hasPrefix "${assetDir}/" relative;
  };

  cargoVendorDir = craneLib.vendorCargoDeps { cargoLockContents = lockText; };
  cargoExtraArgs = "--locked --manifest-path ${transportDir}/Cargo.toml";
  # This standalone workspace keeps Cargo.lock below the source root. Crane's
  # default dependency-only dummy source preserves only a root lockfile, so
  # build the helper once from the real filtered source instead.
  cargoArtifacts = null;
  doNotPostBuildInstallCargoBinaries = true;
  nativeBuildInputs = [
    cmake
    gitMinimal
    ninja
    pkg-config
    rustPlatform.bindgenHook
  ]
  ++ lib.optionals stdenv.hostPlatform.isDarwin [ darwin.autoSignDarwinBinariesHook ];
  strictDeps = true;
  doCheck = false;
  doInstallCheck = true;
  env.CMAKE_POLICY_VERSION_MINIMUM = "3.5";

  installPhaseCommand = ''
    install -Dm755 "${transportDir}/target/release/agy-transport" "$out/bin/agy-transport"
  '';

  installCheckPhase = ''
    helpOutput="$("$out/bin/agy-transport" --help 2>&1)"
    grep -q '^agy-transport ' <<<"$helpOutput"
    serialized="$(
      printf '%s\n' '{"project":"p","requestId":"id","request":{"labels":{"a":"first"}},"model":"m","requestType":"agent"}' \
        | "$out/bin/agy-transport" --serialize
    )"
    test -n "$serialized"
  '';

  passthru = { inherit targetTriple; };
}
