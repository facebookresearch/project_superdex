/*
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

#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

inline constexpr std::string_view kRobotUrdfStampPrefix = "superdex-robot-urdf/1";
inline constexpr std::string_view kRobotUrdfRegenerateMarker = "Regenerate with: ";

struct RobotUrdfBotStamp {
  std::string name;
  std::string physicsHash;
};

struct RobotUrdfPartStamp {
  std::string bot;
  std::string role; // "golden" or "fitted"
  std::string file;
  std::string hash; // physics_hash (for golden) or fit_base_hash (for fitted)
};

struct RobotUrdfStamp {
  std::string headerLine;
  std::string regenerateCommand;
  std::string source;
  std::string sourceHash;
  std::string nameMap;
  std::string nameMapHash;
  std::vector<RobotUrdfBotStamp> bots;
  std::vector<RobotUrdfPartStamp> parts;
  std::string bodyHash;
};

namespace detail {

inline std::string_view TrimAscii(std::string_view s) {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

inline std::vector<std::string_view> SplitWhitespace(std::string_view s) {
  std::vector<std::string_view> tokens;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) {
      ++i;
    }
    if (i >= s.size()) {
      break;
    }
    size_t const start = i;
    while (i < s.size() && s[i] != ' ' && s[i] != '\t' && s[i] != '\r') {
      ++i;
    }
    tokens.push_back(s.substr(start, i - start));
  }
  return tokens;
}

inline uint32_t RotR32(uint32_t v, unsigned int bits) {
  return (v >> bits) | (v << (32u - bits));
}

// Self-contained FIPS 180-4 SHA-256 (zero external deps so superdex::control stays Mochi-free).
inline std::string Sha256Hex(std::string_view data) {
  static constexpr std::array<uint32_t, 64> kK = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
      0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
      0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
      0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
      0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
      0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
      0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
      0xc67178f2u};
  std::array<uint32_t, 8> h = {
      0x6a09e667u,
      0xbb67ae85u,
      0x3c6ef372u,
      0xa54ff53au,
      0x510e527fu,
      0x9b05688cu,
      0x1f83d9abu,
      0x5be0cd19u};

  uint64_t const bitLen = static_cast<uint64_t>(data.size()) * 8ull;
  size_t const totalBlocks = ((data.size() + 9u) + 63u) / 64u;
  auto const readByte = [&](size_t idx) -> uint8_t {
    if (idx < data.size()) {
      return static_cast<uint8_t>(data[idx]);
    }
    if (idx == data.size()) {
      return 0x80u;
    }
    size_t const tailStart = totalBlocks * 64u - 8u;
    if (idx >= tailStart) {
      auto const shift = static_cast<unsigned int>((7u - (idx - tailStart)) * 8u);
      return static_cast<uint8_t>((bitLen >> shift) & 0xffu);
    }
    return 0u;
  };

  for (size_t blk = 0; blk < totalBlocks; ++blk) {
    std::array<uint32_t, 64> w{};
    size_t const base = blk * 64u;
    for (size_t i = 0; i < 16u; ++i) {
      w[i] = (static_cast<uint32_t>(readByte(base + i * 4u)) << 24u) |
          (static_cast<uint32_t>(readByte(base + i * 4u + 1u)) << 16u) |
          (static_cast<uint32_t>(readByte(base + i * 4u + 2u)) << 8u) |
          static_cast<uint32_t>(readByte(base + i * 4u + 3u));
    }
    for (size_t i = 16u; i < 64u; ++i) {
      uint32_t const s0 = RotR32(w[i - 15u], 7u) ^ RotR32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      uint32_t const s1 = RotR32(w[i - 2u], 17u) ^ RotR32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (size_t i = 0; i < 64u; ++i) {
      uint32_t const S1 = RotR32(e, 6u) ^ RotR32(e, 11u) ^ RotR32(e, 25u);
      uint32_t const ch = (e & f) ^ ((~e) & g);
      uint32_t const t1 = hh + S1 + ch + kK[i] + w[i];
      uint32_t const S0 = RotR32(a, 2u) ^ RotR32(a, 13u) ^ RotR32(a, 22u);
      uint32_t const maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t const t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  char hex[65];
  for (size_t i = 0; i < 8u; ++i) {
    std::snprintf(hex + i * 8u, 9u, "%08x", h[i]);
  }
  hex[64] = '\0';
  return std::string(hex, 64u);
}

} // namespace detail

/* @brief Return true when the trimmed first line of an XML comment starts with the exact
 * `superdex-robot-urdf/1` version token (whole line or followed by ASCII space/tab). */
inline bool IsRobotUrdfStampHeader(std::string_view commentBody) {
  size_t linePos = 0;
  while (linePos <= commentBody.size()) {
    size_t const nl = commentBody.find('\n', linePos);
    std::string_view const rawLine = nl == std::string_view::npos
        ? commentBody.substr(linePos)
        : commentBody.substr(linePos, nl - linePos);
    std::string_view const trimmed = detail::TrimAscii(rawLine);
    if (!trimmed.empty()) {
      return trimmed == kRobotUrdfStampPrefix ||
          (trimmed.starts_with(kRobotUrdfStampPrefix) &&
           (trimmed[kRobotUrdfStampPrefix.size()] == ' ' ||
            trimmed[kRobotUrdfStampPrefix.size()] == '\t'));
    }
    if (nl == std::string_view::npos) {
      break;
    }
    linePos = nl + 1;
  }
  return false;
}

/* @brief Compute the canonical `sha256:<hex>` digest of the URDF body bytes after the stamp. */
inline std::string ComputeRobotUrdfBodyHash(std::string_view bodyAfterStamp) {
  return "sha256:" + detail::Sha256Hex(bodyAfterStamp);
}

/* @brief Parse a leading `<!-- superdex-robot-urdf/1 ... -->` provenance stamp comment from a URDF
 * XML document. Enforces the exact version token `superdex-robot-urdf/1` (followed by whitespace
 * or end of line) and rejects comments containing `--` (invalid XML).
 *
 * When @p outBodyAfterStamp is non-null, it receives the exact byte slice after the stamp
 * comment's closing `-->` and its single trailing newline (matching the bytes hashed into
 * `body_hash`). */
inline bool ParseRobotUrdfStamp(
    std::string_view urdfXml,
    RobotUrdfStamp& outStamp,
    std::string_view* outBodyAfterStamp,
    std::string& error) {
  outStamp = RobotUrdfStamp{};
  error.clear();

  size_t pos = 0;
  auto const skipWs = [&](size_t& p) {
    while (p < urdfXml.size() &&
           (urdfXml[p] == ' ' || urdfXml[p] == '\t' || urdfXml[p] == '\r' || urdfXml[p] == '\n')) {
      ++p;
    }
  };

  skipWs(pos);
  if (urdfXml.substr(pos).starts_with("<?xml")) {
    size_t const declEnd = urdfXml.find("?>", pos);
    if (declEnd == std::string_view::npos) {
      error = "Malformed XML declaration in URDF";
      return false;
    }
    pos = declEnd + 2;
    skipWs(pos);
  }

  if (!urdfXml.substr(pos).starts_with("<!--")) {
    error = "URDF does not begin with a superdex-robot-urdf/1 provenance comment";
    return false;
  }
  size_t const commentStart = pos + 4;
  size_t const commentEnd = urdfXml.find("-->", commentStart);
  if (commentEnd == std::string_view::npos) {
    error = "Unterminated superdex-robot-urdf/1 provenance comment";
    return false;
  }

  std::string_view const commentBody = urdfXml.substr(commentStart, commentEnd - commentStart);
  if (commentBody.find("--") != std::string_view::npos ||
      (!commentBody.empty() && commentBody.back() == '-')) {
    error =
        "Invalid XML comment in superdex-robot-urdf/1 stamp: '--' is forbidden inside XML "
        "comments";
    return false;
  }

  size_t bodyStart = commentEnd + 3;
  if (bodyStart < urdfXml.size() && urdfXml[bodyStart] == '\r') {
    ++bodyStart;
  }
  if (bodyStart < urdfXml.size() && urdfXml[bodyStart] == '\n') {
    ++bodyStart;
  }
  if (outBodyAfterStamp != nullptr) {
    *outBodyAfterStamp = urdfXml.substr(bodyStart);
  }

  std::vector<std::string_view> lines;
  size_t linePos = 0;
  while (linePos <= commentBody.size()) {
    size_t const nl = commentBody.find('\n', linePos);
    std::string_view const rawLine = nl == std::string_view::npos
        ? commentBody.substr(linePos)
        : commentBody.substr(linePos, nl - linePos);
    std::string_view const trimmed = detail::TrimAscii(rawLine);
    if (!trimmed.empty()) {
      lines.push_back(trimmed);
    }
    if (nl == std::string_view::npos) {
      break;
    }
    linePos = nl + 1;
  }

  if (lines.empty()) {
    error = "Leading XML comment is empty";
    return false;
  }
  // Exact version token check: must equal `superdex-robot-urdf/1` or start with it followed by WS.
  std::string_view const first = lines[0];
  if (!IsRobotUrdfStampHeader(first)) {
    error = "Leading XML comment is not an exact superdex-robot-urdf/1 provenance stamp";
    return false;
  }
  outStamp.headerLine = std::string(first);
  if (size_t const regenPos = first.find(kRobotUrdfRegenerateMarker);
      regenPos != std::string_view::npos) {
    outStamp.regenerateCommand =
        std::string(detail::TrimAscii(first.substr(regenPos + kRobotUrdfRegenerateMarker.size())));
  }

  for (size_t i = 1; i < lines.size(); ++i) {
    std::string_view const line = lines[i];
    if (line.starts_with("source:")) {
      outStamp.source = std::string(detail::TrimAscii(line.substr(7)));
    } else if (line.starts_with("source_hash:")) {
      outStamp.sourceHash = std::string(detail::TrimAscii(line.substr(12)));
    } else if (line.starts_with("name_map:")) {
      outStamp.nameMap = std::string(detail::TrimAscii(line.substr(9)));
    } else if (line.starts_with("name_map_hash:")) {
      outStamp.nameMapHash = std::string(detail::TrimAscii(line.substr(14)));
    } else if (line.starts_with("body_hash:")) {
      outStamp.bodyHash = std::string(detail::TrimAscii(line.substr(10)));
    } else if (line.starts_with("bot:")) {
      auto const tokens = detail::SplitWhitespace(line);
      RobotUrdfBotStamp bot;
      for (size_t t = 0; t + 1 < tokens.size(); t += 2) {
        if (tokens[t] == "bot:") {
          bot.name = std::string(tokens[t + 1]);
        } else if (tokens[t] == "physics_hash:") {
          bot.physicsHash = std::string(tokens[t + 1]);
        }
      }
      if (bot.name.empty() || bot.physicsHash.empty()) {
        error = "Malformed bot entry in superdex-robot-urdf/1 stamp: " + std::string(line);
        return false;
      }
      outStamp.bots.push_back(std::move(bot));
    } else if (line.starts_with("part:")) {
      auto const tokens = detail::SplitWhitespace(line);
      RobotUrdfPartStamp part;
      std::string hashKey;
      for (size_t t = 0; t + 1 < tokens.size(); t += 2) {
        if (tokens[t] == "part:") {
          part.bot = std::string(tokens[t + 1]);
        } else if (tokens[t] == "role:") {
          part.role = std::string(tokens[t + 1]);
        } else if (tokens[t] == "file:") {
          part.file = std::string(tokens[t + 1]);
        } else if (tokens[t] == "physics_hash:" || tokens[t] == "fit_base_hash:") {
          hashKey = std::string(tokens[t]);
          part.hash = std::string(tokens[t + 1]);
        }
      }
      bool const validRoleHash = (part.role == "golden" && hashKey == "physics_hash:") ||
          (part.role == "fitted" && hashKey == "fit_base_hash:");
      if (part.bot.empty() || part.file.empty() || part.hash.empty() || !validRoleHash) {
        error = "Malformed part entry in superdex-robot-urdf/1 stamp: " + std::string(line);
        return false;
      }
      outStamp.parts.push_back(std::move(part));
    }
  }

  if (outStamp.source.empty() || outStamp.sourceHash.empty() || outStamp.bodyHash.empty() ||
      outStamp.bots.empty()) {
    error = "Incomplete superdex-robot-urdf/1 stamp (requires source, source_hash, bot, body_hash)";
    return false;
  }
  return true;
}

} // namespace superdex::control
