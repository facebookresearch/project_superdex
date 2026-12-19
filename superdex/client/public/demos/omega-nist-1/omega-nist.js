/**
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

  // The header's menus: Explore SuperDex, and on a narrow screen the whole menu.
  (() => {
    const explore = document.getElementById('explore');
    const exploreButton = explore.querySelector('button');
    const setExplore = open => {
      explore.classList.toggle('open', open);
      exploreButton.setAttribute('aria-expanded', String(open));
    };
    exploreButton.addEventListener('click', () => setExplore(!explore.classList.contains('open')));
    document.addEventListener('pointerdown', event => {
      if (!explore.contains(event.target)) {
        setExplore(false);
      }
    });
    const toggle = document.getElementById('menu-toggle');
    const menu = document.getElementById('mobile-menu');
    toggle.addEventListener('click', () => {
      menu.hidden = !menu.hidden;
      toggle.setAttribute('aria-expanded', String(!menu.hidden));
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape') {
        setExplore(false);
        menu.hidden = true;
        toggle.setAttribute('aria-expanded', 'false');
      }
    });
  })();

  const STAGES = [
    {id: 'pegs', title: '1. Pegs'},
    {id: 'gears', title: '2. Gears'},
    {id: 'nuts', title: '3. Nuts'},
    {id: 'connectors', title: '4. Connectors'},
  ];
  // Where each part goes, as the board's own solve tuner seats it: its main body, its rotation in
  // the board's top plate's frame (a rotation vector), the turns about its axis that fit too (fold:
  // N-fold, 0 for any; flip: either end down), and the fixture whose top it goes in at (a hole, a
  // shaft, a screw or a receptacle). Assembly-Assist carries it 10 mm over that and presses it in
  // with `press` [N]. The BNC is turned back 94\u00b0 from where it locks, so that its slots go over
  // the studs. A part with `turn` takes three right-clicks: press it on, turn it clockwise seen
  // from above at up to `turn.speed` [deg/s], pressing with `turn.press` [N], and pull it up. It
  // turns the BNC through `turn.angle` into its detent 4\u00b0 past where it locks, as the solve
  // tuner does, and a nut down its screw's thread (`turn.pitch` [m] a turn) until it stops going
  // down or turning. Once a nut has caught, it is pressed with at most TURN_THREADED_PRESS, so that
  // its turn doesn't strip the thread when it reaches the board.
  const TOP_PLATE = 'nist/fixtures/omega_nist_taskboard1/top_plate';
  const HOVER = 0.01; // [m]
  const hole = name => 'nist/fixtures/omega_nist_taskboard1/hole_' + name;
  const PEG = {flip: true, press: 10};
  const SEATS = {
    round_peg_4mm: {...PEG, body: 'round_peg_4mm/round_peg_4mm', rotation: [0, 0, 0], fold: 0,
                    socket: hole('round_4mm')},
    round_peg_8mm: {...PEG, body: 'round_peg_8mm/round_peg_8mm', rotation: [0, 0, 0], fold: 0,
                    socket: hole('round_8mm')},
    round_peg_12mm: {...PEG, body: 'round_peg_12mm/round_peg_12mm', rotation: [0, 0, 0], fold: 0,
                     socket: hole('round_12mm')},
    round_peg_16mm: {...PEG, body: 'round_peg_16mm/round_peg_16mm', rotation: [0, 0, 0], fold: 0,
                     socket: hole('round_16mm')},
    square_peg_4x4mm: {...PEG, body: 'square_peg_4x4mm/square_peg_4x4mm', rotation: [0, 0, 0],
                       fold: 4, socket: hole('square_4x4mm')},
    rectangular_peg_8x7mm: {...PEG, body: 'rectangular_peg_8x7mm/rectangular_peg_8x7mm',
                            rotation: [0, 0, 1.5708], fold: 2, socket: hole('rectangular_8x7mm')},
    rectangular_peg_12x8mm: {...PEG, body: 'rectangular_peg_12x8mm/rectangular_peg_12x8mm',
                             rotation: [0, 0, 0], fold: 2, socket: hole('rectangular_12x8mm')},
    rectangular_peg_16x10mm: {...PEG, body: 'rectangular_peg_16x10mm/rectangular_peg_16x10mm',
                              rotation: [0, 0, -1.5708], fold: 2,
                              socket: hole('rectangular_16x10mm')},
    gear_t20: {body: 'gear_t20/gear_mod1_t20', rotation: [0, 0, -0.024], fold: 20, press: 10,
               socket: 'nist/fixtures/shaft_t20/gear_shaft'},
    gear_t40: {body: 'gear_t40/gear_mod1_t40', rotation: [0, 0, -1.0047], fold: 40, press: 10,
               socket: 'nist/fixtures/shaft_t40/gear_shaft'},
    gear_t60: {body: 'gear_t60/gear_mod1_t60', rotation: [0, 0, 0.8284], fold: 60, press: 10,
               socket: 'nist/fixtures/shaft_t60/gear_shaft'},
    nut_m4: {body: 'nut_m4/nut_m4x07', rotation: [0, 0, -1.9561], fold: 6, press: 10,
             socket: 'nist/fixtures/screw_m4/screw_m4x07x16mm',
             turn: {pitch: 0.0007, press: 10, speed: 180}},
    nut_m8: {body: 'nut_m8/nut_m8x125', rotation: [0, 0, 3.0646], fold: 6, press: 10,
             socket: 'nist/fixtures/screw_m8/screw_m8x125x18mm',
             turn: {pitch: 0.00125, press: 10, speed: 180}},
    nut_m12: {body: 'nut_m12/nut_m12x175', rotation: [0, 0, -1.2291], fold: 6, press: 10,
              socket: 'nist/fixtures/screw_m12/screw_m12x175x20mm',
              turn: {pitch: 0.00175, press: 10, speed: 180}},
    nut_m16: {body: 'nut_m16/nut_m16x2', rotation: [0, 0, -0.3265], fold: 6, press: 10,
              socket: 'nist/fixtures/screw_m16/screw_m16x2x25mm',
              turn: {pitch: 0.002, press: 10, speed: 180}},
    bnc_male: {body: 'bnc_male/bnc_male/housing', rotation: [0, 0, 1.5708], fold: 2, press: 40,
               socket: 'nist/fixtures/bnc_female/base',
               turn: {angle: -98 * Math.PI / 180, press: 10, speed: 90}},
    usb_a_male: {body: 'usb_a_male/usb_a_male/male_plug', rotation: [-1.2078, -1.2113, -1.2113],
                 fold: 1, press: 15,
                 socket: 'nist/fixtures/usb_a_female/usb_a_female/female_receptacle'},
    ethernet_male: {body: 'ethernet_male/ethernet_male_articulated_cable/end',
                    rotation: [1.2019, 1.2017, -1.2137], fold: 1, press: 15,
                    socket: 'nist/fixtures/ethernet_female/female'},
    waterproof_ss: {body: 'waterproof_ss/mcon_e10_ss/housing', rotation: [-3.1414, 0.0007, -0.0008],
                    fold: 1, press: 40, socket: 'nist/fixtures/waterproof_sp/mcon_e10_sp/housing'},
    dsub_male: {body: 'dsub_male/dsub_male/body', rotation: [0.0013, 0.0012, -1.5708], fold: 1,
                press: 40, socket: 'nist/fixtures/dsub_female/dsub_female/body'},
  };
  // The held body's part (a name of the scene, under nist/): its main body's name and its seat.
  function partOf(held) {
    const seat = SEATS[held.split('/')[1]];
    return seat ? {body: 'nist/' + seat.body, seat} : null;
  }

  // Quaternions [x, y, z, w].
  const fromRotationVector = v => {
    const angle = Math.hypot(...v);
    const s = angle > 1e-9 ? Math.sin(angle / 2) / angle : 0.5;
    return [v[0] * s, v[1] * s, v[2] * s, Math.cos(angle / 2)];
  };
  const toRotationVector = q => {
    const [x, y, z, w] = w0(q);
    const n = Math.hypot(x, y, z);
    const angle = 2 * Math.atan2(n, w);
    return n > 1e-9 ? [x / n * angle, y / n * angle, z / n * angle] : [0, 0, 0];
  };
  const w0 = q => (q[3] < 0 ? q.map(c => -c) : q);
  const multiply = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
  const conjugate = q => [-q[0], -q[1], -q[2], q[3]];
  const angleBetween = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])));
  const aboutZ = angle => [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)];
  const FLIP = [1, 0, 0, 0]; // half a turn about x
  const rotate = (q, v) => multiply(multiply(q, [...v, 0]), conjugate(q)).slice(0, 3);

  // The seat's rotation in the world, among the turns that fit, nearest the part's own.
  function seatedRotation(seat, topPlate, current) {
    const seated = multiply(topPlate, fromRotationVector(seat.rotation));
    let best = null;
    for (const flipped of seat.flip ? [false, true] : [false]) {
      const base = flipped ? multiply(seated, FLIP) : seated;
      const turns = [];
      if (seat.fold === 0) {
        // Any turn about the axis: the one in the part's rotation from the seat.
        const q = multiply(conjugate(base), current);
        const n = Math.hypot(q[2], q[3]);
        turns.push(n > 1e-9 ? [0, 0, q[2] / n, q[3] / n] : [0, 0, 0, 1]);
      } else {
        for (let k = 0; k < seat.fold; ++k) {
          turns.push(aboutZ(2 * Math.PI * k / seat.fold));
        }
      }
      for (const turn of turns) {
        const candidate = multiply(base, turn);
        if (!best || angleBetween(candidate, current) < angleBetween(best, current)) {
          best = candidate;
        }
      }
    }
    return best;
  }

  const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];
  // The recordings: one replay, an episode per stage, in the stages' order.
  const REPLAY = 'replay/omega-nist';
  const SANDBOX = 'tasks/omega_nist/web_sandbox.superdex_tuner';
  // The live scene's camera: from the front, the board's left edge and the kit tray's right edge at
  // the viewport's edges.
  const LIVE_CAMERA = {target: [0.233, 0, 0.009], yaw: -90, pitch: 42, distance: 0.78};
  // Touch screens (phones, tablets) have no right button and no S key: there Assembly-Assist is
  // always on and puts a part in on its own once it is carried near where it goes (autoAssemble),
  // and the controls and options boxes give way to a line under the scene. A tall screen gets a
  // tall scene, seen from the board's left edge: the board in front and the kit tray behind it.
  const TOUCH_UI = matchMedia('(pointer: coarse)').matches;
  const PORTRAIT_CAMERA = {target: [0.15, 0, 0], yaw: 180, pitch: 64, distance: 1.1};
  const portrait = () => TOUCH_UI && innerHeight > innerWidth;
  const liveCamera = () => (portrait() ? PORTRAIT_CAMERA : LIVE_CAMERA);
  let tall = portrait();
  document.body.classList.toggle('touch', TOUCH_UI);
  document.body.classList.toggle('portrait', tall);

  // -- Live ------------------------------------------------------------------------------------

  const live = document.createElement('superdex-scene');
  live.setAttribute('src', SANDBOX);
  live.setAttribute('camera', JSON.stringify(liveCamera()));
  live.setAttribute('loop', 'false');
  live.setAttribute('autoplay', '');
  live.setAttribute('label', '');
  live.setAttribute('lighting', 'studio');
  document.getElementById('live-stage').appendChild(live);
  const liveStatus = document.getElementById('live-status');
  const contacts = document.getElementById('contacts');
  const touchHint = document.getElementById('touch-hint');
  if (TOUCH_UI) {
    touchHint.after(document.getElementById('options'));
    addEventListener('resize', () => {
      if (portrait() !== tall) {
        tall = portrait();
        document.body.classList.toggle('portrait', tall);
        live.setCamera(liveCamera()).catch(() => {});
      }
    });
  }
  let liveRealTime = null;

  live.addEventListener('superdex-loaded', () => {
    contacts.checked = false;
    liveRealTime = null;
  });
  live.addEventListener('superdex-status', event => {
    if (event.detail && event.detail.realTime !== undefined && !event.detail.paused) {
      liveRealTime = event.detail.realTime;
    }
  });
  live.addEventListener('superdex-frame', event => {
    const t = event.detail && event.detail.simTime;
    if (t !== undefined) {
      liveStatus.textContent = t.toFixed(1) + ' s' + (liveRealTime === null ? '' : '  \u00b7  ' +
        liveRealTime.toFixed(2) + '\u00d7 real time');
    }
  });
  const assist = document.getElementById('assist');
  const strength = document.getElementById('strength');
  const strengthValue = document.getElementById('strength-value');
  // The strength slider: 0.5 to 30 N, logarithmic; 5 N turns the gears.
  const strengthOf = t => 0.5 * Math.pow(60, t);
  strength.value = Math.log(10) / Math.log(60);

  // The held part's seat, the rotation it goes in with, and the height Assembly-Assist carries its
  // lowest point at, in the viewer's world: over the top of the fixture it goes in at. Null for a
  // part without a seat.
  async function seatOf(held) {
    const part = partOf(held);
    if (!part) {
      return null;
    }
    const poses = await live.poses();
    const pose = name => poses.find(body => body.name === name);
    const topPlate = pose(TOP_PLATE);
    const body = pose(part.body);
    const socket = pose(part.seat.socket);
    if (!topPlate || !body || !socket) {
      return null;
    }
    const rotation = seatedRotation(
      part.seat, fromRotationVector(topPlate.rotation), fromRotationVector(body.rotation));
    return {...part, rotation, height: socket.hi[2] + HOVER};
  }

  // With Assembly-Assist, a grabbed part lifts over where it goes in, turned the way it goes in, and
  // a right-click lowers it and presses it in, or pulls it back up. Without, a right-click turns
  // it.
  let held = null; // the assisted part, while it is held
  let pressing = false;
  let turning = false; // after a part with `turn` is pressed, the next right-click turns it
  // On a touch screen, what autoAssemble does with the held part: carries it under the finger
  // ('carry'), slides it over its seat ('over'), pushes it in ('push'), turns it ('twist'), is done
  // turning it ('turned'), or lifts it back out ('leave').
  let auto = '';
  let grabs = 0; // the drags so far: a seat found after its drag ended is dropped
  async function takeHold(name) {
    const grab = ++grabs;
    const seat = await seatOf(name);
    const carry = seat && TOUCH_UI ? await carryHeight(seat) : seat && seat.height;
    if (grab !== grabs || !seat) {
      return;
    }
    held = seat;
    held.carry = carry;
    pressing = false;
    turning = false;
    showControls();
    live.orient(toRotationVector(seat.rotation), seat.body).catch(() => {});
    live.assist({on: true, height: carry}).catch(() => {});
    if (TOUCH_UI) {
      autoAssemble(seat);
    }
  }
  function letGo() {
    ++grabs;
    ++turns;
    held = null;
    pressing = false;
    turning = false;
    auto = '';
    showControls();
  }
  live.addEventListener('superdex-grab', event => {
    if (assist.checked) {
      takeHold(event.detail.held);
    }
  });
  // A pressed part with `turn` turns clockwise at up to `turn.speed` [deg/s], which the turn reaches
  // over TURN_RAMP [s], so that it starts gently; its target leads the part by at most TURN_LEAD, so
  // that it can't wind up on a part that sticks.
  const TURN_LEAD = 30 * Math.PI / 180;
  const TURN_RAMP = 0.7;
  const TURN_THREADED_PRESS = 10; // [N]
  // While it turns, the press reaches its force this close under the part [m], so that the part
  // stays on its axis: a nut pressed onto a thread's crest is pushed across by its slope.
  const TURN_REACH = 0.002;
  const twistOf = q => 2 * Math.atan2(q[2], q[3]); // about up [rad]
  const wrap = angle => Math.atan2(Math.sin(angle), Math.cos(angle));
  let turns = 0; // the turns so far: a later one, a lift or a let-go stops the one before
  // A part that autoAssemble holds over its seat stays there across.
  const overOf = part => (part.over ? {over: part.over} : {});
  // Resolves with true once the part is turned, else (stopped) false.
  async function turn(part) {
    const current = ++turns;
    const going = () => current === turns && held === part && turning;
    live.assist({on: true, height: part.height, press: part.seat.turn.press, reach: TURN_REACH,
                 ...overOf(part)}).catch(() => {});
    const {angle, pitch} = part.seat.turn;
    const base = conjugate(part.rotation);
    const start = performance.now();
    let last = start;
    let target = null;
    let previous = null;
    let turned = 0; // clockwise is negative
    const heights = []; // where it was each step, to see it stop going down a thread
    let threaded = false;
    while (going()) {
      const now = (await live.poses()).find(body => body.name === part.body);
      if (!now || !going()) {
        return false;
      }
      const twist = wrap(twistOf(multiply(fromRotationVector(now.rotation), base)));
      turned = previous === null ? twist : turned + wrap(twist - previous);
      previous = twist;
      const time = performance.now();
      heights.push({turned, z: now.position[2], time});
      const speed = part.seat.turn.speed * Math.PI / 180 *
        Math.min(1, (time - start) / 1000 / TURN_RAMP);
      target = Math.max(turned - TURN_LEAD, (target === null ? turned : target) -
                        speed * (time - last) / 1000);
      last = time;
      let done = false;
      if (angle !== undefined) {
        target = Math.max(target, angle);
        done = turned <= angle + 0.03;
      } else {
        // A nut stops once it has caught the thread (gone down a pitch) and then stops turning (half
        // a second turns it less than 10\u00b0) or a whole turn takes it down less than a third of
        // its pitch, or after 40 turns.
        const turnAgo = heights.find(h => h.turned - turned < 2 * Math.PI + 1e-9 &&
                                          h.turned - turned > 2 * Math.PI - 0.5);
        const halfSecondAgo = heights.find(h => time - h.time < 600 && time - h.time > 400);
        const caught = heights[0].z - now.position[2] > pitch;
        if (caught && !threaded && part.seat.turn.press > TURN_THREADED_PRESS) {
          live.assist({on: true, height: part.height, press: TURN_THREADED_PRESS, reach: TURN_REACH,
                       ...overOf(part)}).catch(() => {});
        }
        threaded = caught;
        if ((caught && turnAgo && turnAgo.z - now.position[2] < pitch / 3) ||
            (caught && halfSecondAgo &&
             Math.abs(halfSecondAgo.turned - turned) < 10 * Math.PI / 180) ||
            turned - heights[0].turned < -80 * Math.PI) {
          target = turned;
          done = true;
        }
      }
      live.orient(toRotationVector(multiply(aboutZ(target), part.rotation)), part.body)
        .catch(() => {});
      if (done) {
        return true;
      }
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    return false;
  }
  // A right-click or S on a held part: up, pressed, (turned,) up again.
  function step() {
    ++turns;
    if (pointer) {
      rippleAt(pointer.x, pointer.y);
    }
    if (tipShown) {
      tip.classList.add('clicked');
      tipShown = null; // so that the next tip pops, or this one goes
      setTimeout(() => {
        tip.classList.remove('clicked');
        showTip();
      }, 220);
    }
    if (pressing && held.seat.turn && !turning) {
      turning = true;
      turn(held);
    } else {
      pressing = !pressing;
      turning = false;
      live.assist({on: true, height: held.height, press: pressing ? held.seat.press : 0})
        .catch(() => {});
    }
    showControls();
  }
  live.addEventListener('superdex-rightclick', async event => {
    if (held) {
      step();
      return;
    }
    const seat = await seatOf(event.detail.held);
    if (seat) {
      live.orient(toRotationVector(seat.rotation), seat.body).catch(() => {});
    }
  });
  live.addEventListener('superdex-release', letGo);

  // The controls box over the live scene, for the mode it is in.
  const controls = document.getElementById('controls');
  // The tip at the pointer: a right-click pushes the held part in, or turns it.
  const liveStage = document.getElementById('live-stage');
  const tip = document.getElementById('tip');
  let tipShown = ''; // the kind of tip shown
  function showTip() {
    // On a touch screen, what Assembly-Assist does now: push the part in, or turn it.
    const kind = TOUCH_UI ? (auto === 'over' || auto === 'lower' || auto === 'push' ? 'push'
                             : auto === 'twist' ? 'twist' : '')
      : !assist.checked || !held ? ''
      : !pressing ? 'push'
      : held.seat.turn && !turning ? 'twist' : '';
    // A clicked tip bursts first; the next one pops after.
    if (kind === tipShown || tip.classList.contains('clicked')) {
      return;
    }
    tipShown = kind;
    tip.classList.remove('show');
    if (kind) {
      tip.dataset.kind = kind;
      void tip.offsetWidth; // so that the pop plays again
      tip.classList.add('show');
    }
  }
  function rippleAt(x, y, kind = '') {
    for (const late of [false, true]) {
      const ring = document.createElement('div');
      ring.className = (late ? 'ripple late ' : 'ripple ') + kind;
      ring.style.left = x + 'px';
      ring.style.top = y + 'px';
      ring.addEventListener('animationend', () => ring.remove());
      liveStage.appendChild(ring);
    }
  }
  let pointer = null; // where the pointer is in the live stage [px]
  liveStage.addEventListener('pointermove', event => {
    const box = liveStage.getBoundingClientRect();
    pointer = {x: event.clientX - box.left, y: event.clientY - box.top};
    // On a touch screen, the tip goes over the held part (autoAssemble), out from under the finger.
    if (!TOUCH_UI) {
      tip.style.transform = `translate(${pointer.x + 18}px, ${pointer.y + 14}px)`;
    }
  });
  const fingerAt = event => {
    const touch = event.touches[0];
    if (touch) {
      const box = liveStage.getBoundingClientRect();
      pointer = {x: touch.clientX - box.left, y: touch.clientY - box.top};
    }
  };
  liveStage.addEventListener('touchstart', fingerAt, {passive: true});
  liveStage.addEventListener('touchmove', fingerAt, {passive: true});
  liveStage.addEventListener('pointerleave', () => {
    // A drag past the viewer's edge keeps the pointer: it pans the camera.
    if (!dragging) {
      pointer = null;
      tip.style.transform = 'translate(-200px, -200px)';
    }
  });

  function showControls() {
    showTip();
    if (TOUCH_UI) {
      showTouchHint();
      return;
    }
    const lines = assist.checked ? [
      '<div class="mode">Assembly-Assist on</div>',
      '<b>Left-click and drag</b> a part to pick it up and move it',
      '<b>Right-click</b> or <b>S</b> to ' + (!pressing ? 'push it down'
        : held && held.seat.turn && !turning
          ? 'turn it ' + (held.seat.turn.pitch ? 'down its thread' : 'to lock')
          : 'pull it back up'),
      '<b>Let go</b> to drop it \u00b7 <b>Space</b> turns Assembly-Assist off',
    ] : [
      '<div class="mode">Assembly-Assist off \u00b7 strength ' + strengthValue.textContent +
        '</div>',
      '<b>Left-click and drag</b> a part to pull it by that point',
      '<b>Right-click</b> while holding it to turn it the way it goes in',
      '<b>Space</b> turns Assembly-Assist on',
    ];
    lines.push(
      '<div class="camera">Drag empty space to orbit, right-drag to pan, scroll to zoom; the view ' +
        'follows a part you carry</div>');
    controls.innerHTML =
      lines.map(line => line.startsWith('<div') ? line : '<div>' + line + '</div>').join('');
  }

  // Assembly-Assist on or off, also during a drag; without it, the drags pull as hard as the
  // strength.
  function applyAssist() {
    strength.disabled = assist.checked;
    document.getElementById('strength-option').style.opacity = assist.checked ? 0.45 : 1;
    strengthValue.textContent = strengthOf(Number(strength.value)).toFixed(1) + ' N';
    showControls();
    live.setDragStrength(assist.checked ? 0 : strengthOf(Number(strength.value))).catch(() => {});
    live.held().then(name => {
      if (name && assist.checked && !held) {
        takeHold(name);
      } else if (name && !assist.checked && held) {
        live.assist({on: false}).catch(() => {});
        letGo();
      }
    }).catch(() => {});
  }
  assist.addEventListener('change', applyAssist);
  strength.addEventListener('input', applyAssist);
  live.addEventListener('superdex-loaded', applyAssist);
  if (TOUCH_UI) {
    assist.checked = true;
  }
  showControls();
  // Space, in the scene or on its options, turns Assembly-Assist on and off instead of playing and
  // pausing the scene, or clicking the focused option. S steps a held part as a right-click does,
  // for a trackpad, which can't right-click while it holds the left button.
  const space = event => event.code === 'Space' && !event.altKey && !event.ctrlKey && !event.metaKey;
  liveStage.addEventListener('keydown', event => {
    if (event.code === 'KeyS' && held && !event.altKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        step();
      }
      return;
    }
    if (space(event)) {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        assist.checked = !assist.checked;
        applyAssist();
      }
    }
  }, true);
  liveStage.addEventListener('keyup', event => {
    if (space(event)) {
      event.preventDefault();
      event.stopPropagation();
    }
  }, true);
  contacts.addEventListener('change', () => live.setContacts(contacts.checked).catch(() => {}));

  // -- Touch: a part goes in on its own ----------------------------------------------------------

  // A held part is carried over everything on the board (carryHeight). Once the finger brings its
  // origin within SNAP of where it goes in (the middle of its SOLVED ranges) on screen, as it looks
  // from up there, it slides over it (as it is turned the way it goes in), comes down to HOVER over
  // it, and is pushed in, and a part with `turn`, once it stops going down, turned. A finger LEAVE
  // times as far off lifts it back up and out, then carries it again. SNAP is SNAP_PIXELS, but
  // within SNAP_RANGE [m] at the seat.
  const SNAP_PIXELS = 36;
  const SNAP_RANGE = [0.012, 0.06];
  const LEAVE = 2;
  // Over its seat: within OVER [m] across and OVER_TURN of the way it goes in, or OVER_WAIT [ms]
  // after it is within OVER all the same.
  const OVER = 0.0015;
  const OVER_TURN = 5 * Math.PI / 180;
  const OVER_WAIT = 1500;
  // A part is down, or up, once its lowest point is within LEVEL [m] of where it is taken, or after
  // LEVEL_WAIT [ms]. A pushed part has stopped going down once it goes down less than SETTLED [m]
  // in SETTLE_TIME [ms], and TWIST_WAIT [ms] after the push at the soonest.
  const LEVEL = 0.003;
  const LEVEL_WAIT = 1500;
  const SETTLED = 0.0005;
  const SETTLE_TIME = 300;
  const TWIST_WAIT = 900;
  const AUTO_PERIOD = 80; // [ms]
  const middle = range => (range[0] + range[1]) / 2;

  // How high a part is carried on a touch screen: its lowest point HOVER over the highest point of
  // anything else over the board, also the parts already in it, and at least where it goes in at.
  async function carryHeight(part) {
    const poses = await live.poses().catch(() => []);
    const top = poses.find(body => body.name === TOP_PLATE);
    const own = 'nist/' + part.seat.body.split('/')[0] + '/';
    let height = part.height;
    for (const body of top ? poses : []) {
      const over = [0, 1].every(k => {
        const at = middle([body.lo[k], body.hi[k]]);
        return at >= top.lo[k] && at <= top.hi[k];
      });
      if (over && body.name.startsWith('nist/') && !body.name.startsWith(own)) {
        height = Math.max(height, body.hi[2] + HOVER);
      }
    }
    return height;
  }

  async function autoAssemble(part) {
    const going = () => held === part;
    let since = performance.now();
    let heights = []; // where a pushed part was each time, to see it stop going down
    let aligned = null; // since when it is over its seat [ms]
    const set = (state, options) => {
      auto = state;
      since = performance.now();
      if (options) {
        live.assist({on: true, ...options}).catch(() => {});
      }
      showControls();
    };
    set('carry');
    while (going()) {
      await new Promise(resolve => setTimeout(resolve, AUTO_PERIOD));
      const [aimed, poses] = await Promise.all([
        live.command({op: 'held'}).catch(() => null), live.poses().catch(() => null)]);
      const body = poses && poses.find(other => other.name === part.body);
      const top = poses && poses.find(other => other.name === TOP_PLATE);
      if (!going() || !aimed || !aimed.aim || !body || !top) {
        continue;
      }
      const ranges = SOLVED[part.seat.body];
      const seat = rotate(fromRotationVector(top.rotation),
                          [middle(ranges[0]), middle(ranges[1]), 0])
        .map((v, k) => v + top.position[k]);
      const across = point => Math.hypot(point[0] - seat[0], point[1] - seat[1]);
      // Where the seat, the finger's aim and the part are on screen, and how many pixels a meter is
      // at the seat.
      const [at, aimAt, partAt, x, y] = await Promise.all([
        seat, aimed.aim, body.position, [seat[0] + 0.01, seat[1], seat[2]],
        [seat[0], seat[1] + 0.01, seat[2]],
      ].map(point => live.project(point).catch(() => null)));
      if (!going() || !at || !aimAt || !x || !y) {
        continue;
      }
      const pixels =
        100 * Math.max(Math.hypot(x.x - at.x, x.y - at.y), Math.hypot(y.x - at.x, y.y - at.y));
      const snap =
        Math.min(SNAP_RANGE[1] * pixels, Math.max(SNAP_RANGE[0] * pixels, SNAP_PIXELS));
      const off = Math.hypot(aimAt.x - at.x, aimAt.y - at.y);
      const time = performance.now();
      const level = height => Math.abs(body.lo[2] - height) < LEVEL || time - since > LEVEL_WAIT;
      if (auto === 'carry' || auto === 'leave') {
        if (off < snap) {
          part.over = seat;
          aligned = null;
          set('over', {height: part.carry, over: seat});
          rippleAt(at.x, at.y);
        } else if (auto === 'leave' && level(part.carry)) {
          delete part.over;
          set('carry', {height: part.carry});
        }
      } else if (off > LEAVE * snap) {
        ++turns;
        pressing = false;
        turning = false;
        set('leave', {height: part.carry, over: part.over});
      } else if (auto === 'over') {
        const turned = angleBetween(fromRotationVector(body.rotation), part.rotation);
        aligned = across(body.position) < OVER ? aligned || time : null;
        if (aligned && (turned < OVER_TURN || time - aligned > OVER_WAIT)) {
          set('lower', {height: part.height, over: part.over});
        }
      } else if (auto === 'lower' && level(part.height)) {
        pressing = true;
        heights = [];
        set('push', {height: part.height, over: part.over, press: part.seat.press});
      } else if (auto === 'push' && part.seat.turn) {
        heights.push({z: body.position[2], time});
        const before = heights.find(h => time - h.time <= SETTLE_TIME);
        if (time - since > TWIST_WAIT && time - heights[0].time >= SETTLE_TIME &&
            before.z - body.position[2] < SETTLED) {
          turning = true;
          set('twist');
          turn(part).then(done => done && going() && auto === 'twist' && set('turned'));
        }
      }
      if (partAt) {
        const box = liveStage.getBoundingClientRect();
        const x = Math.min(box.width - tip.offsetWidth - 4, Math.max(4, partAt.x + 16));
        tip.style.transform = `translate(${x}px, ${Math.max(4, partAt.y - 52)}px)`;
      }
      showTouchHint();
    }
  }

  // The line under the scene on a touch screen: what to do next.
  function showTouchHint() {
    const solved = held && game.solved.has(held.seat.body);
    const text = !held ? '<b>Drag a part</b> from the tray to where it goes on the board: once ' +
        'it is close, it goes in on its own. Two fingers turn and zoom the view.'
      : solved && (auto === 'push' || auto === 'turned') ? 'In place: <b>let go</b>'
      : auto === 'over' || auto === 'lower' || auto === 'push'
        ? 'Pushing it in \u00b7 move away to lift it back out'
      : auto === 'twist' ? 'Turning it ' + (held.seat.turn.pitch ? 'down its thread' : 'to lock') +
        ' \u00b7 move away to lift it back out'
      : auto === 'turned' ? 'Done: <b>let go</b>'
      : 'Bring it close to where it goes on the board';
    if (touchHint.innerHTML !== text) {
      touchHint.innerHTML = text;
    }
  }

  // -- The game: a stopwatch from the first pick-up, and the parts in place -------------------

  // Where each part is in place: its origin's ranges in the top plate's frame [m], the stage
  // tasks' success criteria (omega_nist_*.superdex_task), but for the nuts, which count once they
  // are about two and a half turns down their screws' threads from where they sit on the tips.
  const SOLVED = {
    'round_peg_4mm/round_peg_4mm': [[-0.00045, 0.00155], [0.154176, 0.156176], [-0.02049, 0.03151]],
    'round_peg_8mm/round_peg_8mm': [[0.07455, 0.07655], [0.154176, 0.156176], [-0.02049, 0.03151]],
    'round_peg_12mm/round_peg_12mm': [[0.14955, 0.15155], [-0.070824, -0.068824],
                                      [-0.02049, 0.03151]],
    'round_peg_16mm/round_peg_16mm': [[-0.07545, -0.07345], [-0.070824, -0.068824],
                                      [-0.02049, 0.03151]],
    'square_peg_4x4mm/square_peg_4x4mm': [[-0.00045, 0.00155], [0.004176, 0.006176],
                                          [-0.02049, 0.03151]],
    'rectangular_peg_8x7mm/rectangular_peg_8x7mm': [[-0.07545, -0.07345], [0.079176, 0.081176],
                                                    [-0.02049, 0.03151]],
    'rectangular_peg_12x8mm/rectangular_peg_12x8mm': [[0.14955, 0.15155], [0.004176, 0.006176],
                                                      [-0.02049, 0.03151]],
    'rectangular_peg_16x10mm/rectangular_peg_16x10mm': [[0.14955, 0.15155], [0.154176, 0.156176],
                                                        [-0.02049, 0.03151]],
    'gear_t20/gear_mod1_t20': [[-0.03045, -0.02845], [-0.145824, -0.143824], [0.01297, 0.01497]],
    'gear_t40/gear_mod1_t40': [[-0.00045, 0.00155], [-0.145824, -0.143824], [0.01297, 0.01497]],
    'gear_t60/gear_mod1_t60': [[0.04955, 0.05155], [-0.145824, -0.143824], [0.01297, 0.01497]],
    'nut_m4/nut_m4x07': [[-0.00045, 0.00155], [-0.070824, -0.068824], [0.00847, 0.0133]],
    'nut_m8/nut_m8x125': [[0.14955, 0.15155], [-0.145824, -0.143824], [0.00847, 0.0134]],
    'nut_m12/nut_m12x175': [[-0.07545, -0.07345], [0.154176, 0.156176], [0.00847, 0.0133]],
    'nut_m16/nut_m16x2': [[-0.15045, -0.14845], [-0.145824, -0.143824], [0.00847, 0.0171]],
    'bnc_male/bnc_male/housing': [[-0.00145, 0.00255], [0.085676, 0.089676], [0.00797, 0.00997]],
    'usb_a_male/usb_a_male/male_plug': [[0.14855, 0.15255], [0.078176, 0.082176],
                                        [0.04129, 0.04329]],
    'ethernet_male/ethernet_male_articulated_cable/end': [[-0.15145, -0.14745],
                                                          [0.156001, 0.160001], [0.03117, 0.03317]],
    'waterproof_ss/mcon_e10_ss/housing': [[0.07355, 0.07755], [0.003176, 0.007176],
                                          [0.044214, 0.046214]],
    'dsub_male/dsub_male/body': [[-0.07645, -0.07245], [0.003176, 0.007176], [0.048381, 0.050381]],
  };
  const PARTS = Object.keys(SOLVED).length;
  // The best time [ms], in the page's local storage, where the page may keep one (a sandboxed
  // frame may not).
  const BEST = 'superdex-omega-nist-best';
  const bestTime = () => {
    try {
      return Number(localStorage.getItem(BEST)) || Infinity;
    } catch {
      return Infinity;
    }
  };
  const keepBest = time => {
    try {
      localStorage.setItem(BEST, String(time));
    } catch {}
  };
  const hud = document.getElementById('hud');
  const clockText = document.getElementById('time');
  const count = document.getElementById('count');
  const fill = document.getElementById('fill');
  document.getElementById('total').textContent = PARTS;
  const game = {start: null, end: null, solved: new Set()};
  const clock = ms => {
    const minutes = Math.floor(ms / 60000);
    return minutes + ':' + ((ms - minutes * 60000) / 1000).toFixed(2).padStart(5, '0');
  };
  const restartAnimation = element => {
    element.classList.remove('up', 'down');
    void element.offsetWidth; // so that the animation plays again
  };

  function resetGame() {
    game.start = game.end = null;
    game.solved = new Set();
    hud.classList.remove('running', 'done');
    clockText.textContent = clock(0);
    count.textContent = '0';
    fill.style.width = '0%';
    liveStage.querySelectorAll('.banner, .confetti').forEach(element => element.remove());
  }
  function startGame() {
    if (game.start !== null) {
      return;
    }
    game.start = performance.now();
    hud.classList.add('running');
    const tick = () => {
      if (game.start !== null && game.end === null) {
        clockText.textContent = clock(performance.now() - game.start);
        requestAnimationFrame(tick);
      }
    };
    requestAnimationFrame(tick);
    watchParts(game.start);
  }
  // Which parts are in place, a few times a second, also one still held: its +1 says to let go.
  async function watchParts(start) {
    while (game.start === start && game.end === null) {
      const poses = await live.poses();
      const top = poses.find(body => body.name === TOP_PLATE);
      if (game.start !== start || !top) {
        return;
      }
      const inverse = conjugate(fromRotationVector(top.rotation));
      const now = new Set();
      for (const [name, ranges] of Object.entries(SOLVED)) {
        const body = poses.find(other => other.name === 'nist/' + name);
        if (!body) {
          continue;
        }
        const local = rotate(inverse, body.position.map((v, k) => v - top.position[k]));
        if (local.every((v, k) => v >= ranges[k][0] && v <= ranges[k][1])) {
          now.add(name);
          if (!game.solved.has(name)) {
            partIn(body);
          }
        }
      }
      if (now.size !== game.solved.size) {
        restartAnimation(count);
        count.classList.add(now.size > game.solved.size ? 'up' : 'down');
      }
      game.solved = now;
      count.textContent = now.size;
      fill.style.width = (100 * now.size / PARTS) + '%';
      if (now.size === PARTS) {
        finishGame();
        return;
      }
      await new Promise(resolve => setTimeout(resolve, 300));
    }
  }
  // A gold ring and a +1 where a part went in.
  async function partIn(body) {
    const at = await live.project(body.position).catch(() => null);
    if (!at) {
      return;
    }
    rippleAt(at.x, at.y, 'gold');
    const plus = document.createElement('div');
    plus.className = 'plus';
    plus.textContent = '+1';
    plus.style.left = at.x + 'px';
    plus.style.top = at.y + 'px';
    plus.addEventListener('animationend', () => plus.remove());
    liveStage.appendChild(plus);
  }
  function finishGame() {
    game.end = performance.now();
    const time = game.end - game.start;
    clockText.textContent = clock(time);
    hud.classList.remove('running');
    hud.classList.add('done');
    const best = bestTime();
    if (time < best) {
      keepBest(time);
    }
    const banner = document.createElement('div');
    banner.className = 'banner';
    banner.innerHTML = '<div class="big">Solved!</div><div class="time">' + clock(time) +
      '</div><div class="best">' +
      (time < best ? (best < Infinity ? 'New best!' : 'Your first solve') : 'Best ' + clock(best)) +
      '</div><div class="again">\u21ba puts the parts back on the tray</div>';
    banner.addEventListener('animationend', event => {
      if (event.animationName === 'banner-out') {
        banner.remove();
      }
    });
    liveStage.appendChild(banner);
    confetti();
  }
  // Confetti from the bottom corners, then a burst from the middle.
  function confetti() {
    const canvas = document.createElement('canvas');
    canvas.className = 'confetti';
    const box = liveStage.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    canvas.width = box.width * scale;
    canvas.height = box.height * scale;
    liveStage.appendChild(canvas);
    const draw = canvas.getContext('2d');
    draw.scale(scale, scale);
    const colors = ['#ffb347', '#ffcf6b', '#ffffff', '#6bc7ff', '#ff6b9a', '#8dff8a'];
    const pieces = [];
    const burst = (x, y, direction, spread, n) => {
      for (let i = 0; i < n; ++i) {
        const angle = direction + (Math.random() - 0.5) * spread;
        const speed = 5 + Math.random() * 10;
        pieces.push({x, y, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
                     w: 5 + Math.random() * 6, h: 3 + Math.random() * 4, turn: Math.random() * 6,
                     spin: (Math.random() - 0.5) * 0.4, color: colors[i % colors.length], age: 0});
      }
    };
    burst(0, box.height, -Math.PI / 3, 0.9, 90);
    burst(box.width, box.height, -2 * Math.PI / 3, 0.9, 90);
    setTimeout(() => burst(box.width / 2, box.height * 0.38, 0, 2 * Math.PI, 120), 250);
    setTimeout(() => {
      burst(0, box.height, -Math.PI / 4, 0.7, 60);
      burst(box.width, box.height, -3 * Math.PI / 4, 0.7, 60);
    }, 900);
    let last = performance.now();
    const frame = time => {
      const step = Math.min(0.05, (time - last) / 1000) * 60;
      last = time;
      draw.clearRect(0, 0, box.width, box.height);
      let flying = 0;
      for (const piece of pieces) {
        piece.vy += 0.22 * step;
        piece.vx *= Math.pow(0.985, step);
        piece.vy *= Math.pow(0.985, step);
        piece.x += piece.vx * step;
        piece.y += piece.vy * step;
        piece.turn += piece.spin * step;
        piece.age += step;
        if (piece.y > box.height + 20 || piece.age > 300) {
          continue;
        }
        ++flying;
        draw.save();
        draw.translate(piece.x, piece.y);
        draw.rotate(piece.turn);
        draw.globalAlpha = Math.max(0, 1 - piece.age / 300);
        draw.fillStyle = piece.color;
        draw.fillRect(-piece.w / 2, -piece.h / 2, piece.w,
                      piece.h * Math.max(0.2, Math.abs(Math.cos(piece.turn * 2))));
        draw.restore();
      }
      if (flying > 0 || pieces.length < 420) {
        requestAnimationFrame(frame);
      } else {
        canvas.remove();
      }
    };
    requestAnimationFrame(frame);
  }
  live.addEventListener('superdex-grab', startGame);
  live.addEventListener('superdex-loaded', resetGame);

  // A part that falls off the bench, and is let go of, goes back to where it lay on the kit tray, at
  // rest, with a blue ring and a ↺ there.
  const FALLEN = -0.15; // [m]: the bench's top is at -0.025
  let watches = 0;
  async function watchFalls() {
    const watch = ++watches;
    while (watch === watches) {
      await new Promise(resolve => setTimeout(resolve, 400));
      const [poses, holding] = await Promise.all([
        live.poses().catch(() => []), live.held().catch(() => null)]);
      for (const seat of Object.values(SEATS)) {
        const name = 'nist/' + seat.body;
        const body = poses.find(other => other.name === name);
        if (watch !== watches || !body || body.position[2] > FALLEN ||
            (holding && holding.split('/')[1] === seat.body.split('/')[0])) {
          continue;
        }
        await live.respawn(name).catch(() => null);
        setTimeout(async () => {
          const back = (await live.poses().catch(() => [])).find(other => other.name === name);
          const at = back && await live.project(back.position).catch(() => null);
          if (!at) {
            return;
          }
          rippleAt(at.x, at.y, 'back');
          const mark = document.createElement('div');
          mark.className = 'plus back';
          mark.textContent = '\u21ba';
          mark.style.left = at.x + 'px';
          mark.style.top = at.y + 'px';
          mark.addEventListener('animationend', () => mark.remove());
          liveStage.appendChild(mark);
        }, 100);
      }
    }
  }
  live.addEventListener('superdex-loaded', watchFalls);

  // While a part is held, and not pressed, the camera follows the pointer: past FOLLOW_ZONE of the
  // way from the viewer's middle to its edge, it pans that way, faster the farther out, up to
  // FOLLOW_SPEED [m/s] at the edge, at the live camera's distance (farther, faster), and eases in
  // and out over FOLLOW_EASE [s]; within the bench (FOLLOW_LIMITS, the target's x and y ranges
  // [m]). The held part stays under the pointer as the view moves. A finger, which a phone's small
  // view keeps near its edges, pans only from farther out.
  const FOLLOW_ZONE = TOUCH_UI ? 0.7 : 0.55;
  const FOLLOW_SPEED = 0.45;
  const FOLLOW_EASE = 0.25;
  const FOLLOW_LIMITS = [[-0.4, 0.85], [-0.4, 0.4]];
  let dragging = false;
  let panning = false;
  async function edgePan() {
    if (panning) {
      return;
    }
    panning = true;
    let camera = await live.getCamera().catch(() => null);
    let last = performance.now();
    let velocity = [0, 0]; // across and into the view [m/s]
    // How far out the pointer is along one axis: 0 within the zone, 1 at the edge and past it.
    const out = u => {
      const d = Math.abs(2 * u - 1);
      return Math.sign(2 * u - 1) * Math.min(1, Math.max(0, (d - FOLLOW_ZONE) / (1 - FOLLOW_ZONE)));
    };
    while ((dragging || Math.hypot(...velocity) > 1e-3) && camera) {
      await new Promise(resolve => requestAnimationFrame(resolve));
      const time = performance.now();
      const dt = Math.min(0.05, (time - last) / 1000);
      last = time;
      const box = liveStage.getBoundingClientRect();
      const follow = dragging && pointer && !pressing && !(held && held.over);
      const ox = follow ? out(pointer.x / box.width) : 0;
      const oy = follow ? out(pointer.y / box.height) : 0;
      const speed = FOLLOW_SPEED * camera.distance / LIVE_CAMERA.distance;
      const wanted = [Math.sign(ox) * ox * ox * speed, -Math.sign(oy) * oy * oy * speed];
      const ease = 1 - Math.exp(-dt / FOLLOW_EASE);
      velocity = velocity.map((v, k) => v + (wanted[k] - v) * ease);
      if (Math.hypot(...velocity) < 1e-3) {
        continue;
      }
      // Across the view and into it, on the bench, from the camera's yaw.
      const yaw = camera.yaw * Math.PI / 180;
      const [across, into] = velocity.map(v => v * dt);
      const target = [
        camera.target[0] - Math.sin(yaw) * across - Math.cos(yaw) * into,
        camera.target[1] + Math.cos(yaw) * across - Math.sin(yaw) * into,
        camera.target[2],
      ].map((v, k) => k < 2 ? Math.min(FOLLOW_LIMITS[k][1], Math.max(FOLLOW_LIMITS[k][0], v)) : v);
      camera = (await live.setCamera({target}).catch(() => null)) || camera;
    }
    panning = false;
  }
  live.addEventListener('superdex-grab', () => {
    dragging = true;
    edgePan();
  });
  live.addEventListener('superdex-release', () => {
    dragging = false;
  });

  // -- Recorded --------------------------------------------------------------------------------

  const stageOfHash = () => STAGES.find(s => '#' + s.id === location.hash) || STAGES[0];
  const stageUrl = stage => {
    const url = new URL(location.href);
    url.hash = stage.id;
    return url.href;
  };
  const tabs = document.getElementById('tabs');
  const replayStatus = document.getElementById('replay-status');
  const next = document.getElementById('next');
  let current = stageOfHash();
  let speed = 1;
  // The replay's episode starts and length, once it loads.
  let starts = null;
  let duration = 0;

  const replay = document.createElement('superdex-scene');
  replay.setAttribute('src', REPLAY);
  replay.setAttribute('loop', 'true');
  replay.setAttribute('autoplay', '');
  replay.setAttribute('label', '');
  document.getElementById('replay-stage').appendChild(replay);

  for (const stage of STAGES) {
    const tab = document.createElement('a');
    tab.dataset.stage = stage.id;
    tab.href = stageUrl(stage);
    tab.textContent = stage.title;
    tabs.appendChild(tab);
  }
  const speedBox = document.getElementById('speed');
  for (const value of SPEEDS) {
    const button = document.createElement('button');
    button.textContent = (value === 0.25 ? '\u00bc' : value === 0.5 ? '\u00bd' : value) + '\u00d7';
    button.dataset.speed = value;
    button.title = value + ' times real time';
    button.addEventListener('click', () => setSpeed(value));
    speedBox.appendChild(button);
  }

  function setSpeed(value) {
    speed = value;
    for (const button of speedBox.querySelectorAll('button')) {
      button.classList.toggle('active', Number(button.dataset.speed) === value);
    }
    if (starts) {
      replay.setSpeed(value).catch(() => {});
    }
  }

  function showStage() {
    for (const tab of tabs.children) {
      tab.classList.toggle('active', tab.dataset.stage === current.id);
    }
  }

  // A stage of the replay: where it starts and ends in the playlist.
  const stageStart = i => starts[i] || 0;
  const stageEnd = i => (i + 1 < starts.length ? starts[i + 1] : duration);
  const stageAt = t => {
    let i = 0;
    while (i + 1 < starts.length && starts[i + 1] <= t + 1e-6) {
      ++i;
    }
    return i;
  };

  replay.addEventListener('superdex-loaded', event => {
    const info = event.detail || {};
    starts = (info.episodes || []).map(episode => episode.start || 0);
    duration = info.duration || 0;
    // The speed is the runtime's; set it again with each load all the same.
    setSpeed(speed);
    if (STAGES.indexOf(current) > 0) {
      replay.setEpisode(STAGES.indexOf(current)).catch(() => {});
    }
  });
  replay.addEventListener('superdex-frame', event => {
    const t = event.detail && event.detail.simTime;
    if (t === undefined || !starts) {
      return;
    }
    // The stages play one after another. At a stage's end, on to the next one (the tab follows),
    // or back to its start; scrubbing to another stage switches to it.
    const i = STAGES.indexOf(current);
    const at = stageAt(t);
    const crossed = at === (i + 1) % STAGES.length && t - stageStart(at) < 2 * speed;
    if (!next.checked && (crossed || (at === i && t > stageEnd(i) - 0.25))) {
      replay.seek(stageStart(i)).catch(() => {});
      return;
    }
    if (at !== i) {
      current = STAGES[at];
      history.replaceState(null, '', stageUrl(current));
      showStage();
    }
    replayStatus.innerHTML = '<span class="stage">' + current.title.replace(/^\d+\. /, '') +
      '</span>  ' + (t - stageStart(at)).toFixed(1) + ' / ' +
      (stageEnd(at) - stageStart(at)).toFixed(1) + ' s  \u00b7  speed ' + speed + '\u00d7';
  });
  window.addEventListener('hashchange', () => {
    current = stageOfHash();
    showStage();
    replay.setEpisode(STAGES.indexOf(current)).then(() => replay.play()).catch(() => {});
  });
  showStage();
  setSpeed(1);
