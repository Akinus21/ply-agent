class PlyAgent < Formula
  desc "Ply worker: probes this machine, registers with Ply Orchestrate, and runs its one assigned layer slice"
  homepage "https://github.com/Akinus21/ply-agent"
  version "{{VERSION}}"

  on_intel do
    url "{{URL}}"
    sha256 "{{SHA256}}"
  end

  on_arm do
    url "{{URL_ARM}}"
    sha256 "{{SHA256_ARM}}"
  end

  def install
    bin.install "ply-agent"
  end

  service do
    run [opt_bin/"ply-agent"]
    keep_alive true
    log_path var/"log/ply-agent.log"
    error_log_path var/"log/ply-agent.log"
  end

  test do
    assert_predicate bin/"ply-agent", :executable?
    assert_match "ply-agent", shell_output("#{bin}/ply-agent --version")
  end
end
