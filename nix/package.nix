{
  lib,
  callPackage,
  cudaPackages,
  autoAddDriverRunpath,
  enableQwen4 ? true,
  enableInkling2 ? true,
  enableM5 ? true,
  enableGlimmer ? true,
}:
let
  inherit (cudaPackages) backendStdenv;
  cudaHome = callPackage ./cuda-home.nix { };
in
backendStdenv.mkDerivation {
  pname = "sparkles";
  version = "1.8.0";

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Makefile
      ../src
      ../tests
      ../tools/quant_helper.cu
    ];
  };

  nativeBuildInputs = [
    cudaPackages.cuda_nvcc
    autoAddDriverRunpath
  ];

  buildInputs = with cudaPackages; [
    cuda_cudart
    libcublas
  ];

  makeFlags = [
    "CUDA_HOME=${cudaHome}"
    "ENABLE_QWEN4=${if enableQwen4 then "1" else "0"}"
    "ENABLE_INKLING2=${if enableInkling2 then "1" else "0"}"
    "ENABLE_M5=${if enableM5 then "1" else "0"}"
    "ENABLE_GLIMMER=${if enableGlimmer then "1" else "0"}"
  ];

  # `all` builds server plus each enabled per-model standalone engine binary.
  buildFlags =
    [ "server" "cli" ]
    ++ lib.optional enableQwen4 "build/qwen4_engine"
    ++ lib.optional enableInkling2 "build/inkling2_engine"
    ++ lib.optional enableM5 "build/m5_engine"
    ++ lib.optional enableGlimmer "build/glimmer_engine";

  enableParallelBuilding = true;

  installPhase = ''
    runHook preInstall
    install -Dm755 build/sparkles_server -t $out/bin
    install -Dm755 build/sparkles -t $out/bin
    if [ -e build/qwen4_engine ]; then
      install -Dm755 build/qwen4_engine -t $out/bin
    fi
    if [ -e build/inkling2_engine ]; then
      install -Dm755 build/inkling2_engine -t $out/bin
    fi
    if [ -e build/m5_engine ]; then
      install -Dm755 build/m5_engine -t $out/bin
    fi
    if [ -e build/glimmer_engine ]; then
      install -Dm755 build/glimmer_engine -t $out/bin
    fi
    runHook postInstall
  '';

  # libcuda.so comes from the driver (/run/opengl-driver/lib), added to the
  # RUNPATH by autoAddDriverRunpath.
  passthru = { inherit cudaHome; };

  meta = {
    description = "Ad-hoc SM121 CUDA inference engine & OpenAI-compatible server for NVIDIA DGX Spark (GB10)";
    mainProgram = "sparkles_server";
    platforms = [ "aarch64-linux" ];
  };
}
