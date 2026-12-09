import type {
  BuiltInPropKind,
  CanvasTarget,
  CompanionMood,
  CompanionResponse,
  GardenWeather,
  HairColorId,
  InteractPropStep,
  LandmarkTarget,
  OutfitThemeId,
  TimeOfDay,
  WorldProp,
} from '../types';

export interface LocalRouterContext {
  props: readonly WorldProp[];
  wearHat: boolean;
  timeOfDay: TimeOfDay;
  weather: GardenWeather;
  lanternBoosted: boolean;
  gardenBloomLevel: number;
  mailboxLetters: readonly string[];
  activeCanvas: CanvasTarget;
}

const lineCursor = new Map<string, number>();

function pickLine(key: string, options: readonly string[]): string {
  const idx = lineCursor.get(key) ?? 0;
  lineCursor.set(key, (idx + 1) % options.length);
  return options[idx % options.length];
}

/**
 * Sentences that deserve the big LLM (open-ended chat, creative drawing,
 * teaching rules, guessing games, custom standees, or taking a game turn).
 */
function shouldPassThroughToLlm(clean: string): boolean {
  if (!clean || clean.length > 115) return true;
  if (clean.startsWith('[')) return true;

  // Multi-sentence or clearly conversational/philosophical questions
  if (
    /\b(why|explain|tell me a story|what do you think|how do you feel|who are you|what are you|favorite|remember that|from now on|teach you|guess what|your move|your turn|let'?s play|draw me|sketch me|paint me|draw a |sketch a |make a tiny|paper gift|look at what i drew|look at the )\b/i.test(
      clean,
    )
  ) {
    return true;
  }

  // Anything asking "what is ..." (except "what's in the mailbox")
  if (
    /\bwhat(?:'s| is)\b/i.test(clean) &&
    !/\b(mail|mailbox|letter|note)\b/i.test(clean)
  ) {
    return true;
  }

  return false;
}

interface PropPattern {
  kind: BuiltInPropKind;
  interaction: InteractPropStep['interaction'];
  match: RegExp;
  spawnLines: readonly string[];
  useLines: readonly string[];
  mood: CompanionMood;
}

const PROP_PATTERNS: readonly PropPattern[] = [
  {
    kind: 'music_box',
    interaction: 'wind',
    match: /\b(music\s*box|carousel|melody\s*box)\b/i,
    spawnLines: [
      'oh! i brought the little music box out.',
      'here it is... want me to wind it?',
      'careful... it turns warm when it plays.',
    ],
    useLines: [
      'shh... listen. it’s turning bright again.',
      'wait—don’t stop it. i like this tiny song.',
      'oh!! the colors came back when it spun.',
    ],
    mood: 'happy',
  },
  {
    kind: 'dice',
    interaction: 'roll',
    match: /\b(dice|die)\b/i,
    spawnLines: [
      'i found the little cube with dots!',
      'here’s the die... should we roll it?',
    ],
    useLines: [
      'clack clack... ooh, look what number landed!',
      'i rolled it! is that a good number?',
    ],
    mood: 'curious',
  },
  {
    kind: 'ball',
    interaction: 'kick',
    match: /\b(ball)\b/i,
    spawnLines: [
      'i dropped a round gray ball here.',
      'look, another bumpy ball.',
    ],
    useLines: [
      'boop! there it rolls.',
      'heave... oops, it rolled sideways.',
      'kick! wait—come back, little ball.',
    ],
    mood: 'happy',
  },
  {
    kind: 'paper_plane',
    interaction: 'kick',
    match: /\b(paper\s*plane|airplane|plane)\b/i,
    spawnLines: [
      'i folded a pointy paper plane!',
      'here’s a paper plane... does it really fly?',
    ],
    useLines: [
      'whoosh!! it went so far!',
      'whee—oh, it wobbled a tiny bit.',
    ],
    mood: 'happy',
  },
  {
    kind: 'teacup',
    interaction: 'sip',
    match: /\b(tea\s*cup|tea|matcha|cup)\b/i,
    spawnLines: [
      'i set down a tiny warm teacup.',
      'here’s a little cup... it smells nice.',
    ],
    useLines: [
      'sip... mm. warm.',
      'careful, it’s still a tiny bit hot.',
    ],
    mood: 'happy',
  },
  {
    kind: 'pinwheel',
    interaction: 'toggle_color',
    match: /\b(pinwheel)\b/i,
    spawnLines: [
      'look! a papery pinwheel.',
      'i put the pinwheel out for the breeze.',
    ],
    useLines: [
      'whirrr... it spins so fast when you blow on it!',
      'look at the paper blades go.',
    ],
    mood: 'curious',
  },
  {
    kind: 'bell',
    interaction: 'inspect',
    match: /\b(hand\s*bell|small\s*bell|bell)\b/i,
    spawnLines: [
      'i placed the little bell down. ring it if you want me!',
      'here’s the shiny bell.',
    ],
    useLines: [
      'ding! ...oh! i rang it myself.',
      'ting-ting! it sounds so clear in here.',
    ],
    mood: 'surprised',
  },
  {
    kind: 'telescope',
    interaction: 'inspect',
    match: /\b(telescope)\b/i,
    spawnLines: [
      'i set up the sky tube! ...telescope, right?',
      'here’s the telescope. let’s peek up.',
    ],
    useLines: [
      'squint... wait, the paper sky looks closer!',
      'ooh... i can see tiny ink speckles up there.',
    ],
    mood: 'curious',
  },
  {
    kind: 'bubble_wand',
    interaction: 'toggle_color',
    match: /\b(bubble\s*wand|bubbles?)\b/i,
    spawnLines: [
      'ooh, the bubble wand! ready?',
      'i got the little bubble wand out.',
    ],
    useLines: [
      'poof! look at them float—pop!',
      'tiny shiny circles everywhere!!',
    ],
    mood: 'happy',
  },
  {
    kind: 'ukulele',
    interaction: 'toggle_color',
    match: /\b(ukulele|guitar|strum)\b/i,
    spawnLines: [
      'i brought out the tiny ukulele.',
      'here’s the little string thing... ukulele!',
    ],
    useLines: [
      'plunk... strum! hey, that sounded pretty.',
      'plink-plonk! i’m still learning the strings.',
    ],
    mood: 'happy',
  },
  {
    kind: 'camera',
    interaction: 'inspect',
    match: /\b(camera|photo|picture|snapshot)\b/i,
    spawnLines: [
      'i put the tiny camera down. say cheese?',
      'ooh, the clicky camera box!',
    ],
    useLines: [
      'click!! wait—did i blink?',
      'snap! hold still, i’m posing!',
    ],
    mood: 'happy',
  },
];

function matchLandmark(clean: string): LandmarkTarget | null {
  if (/\b(street\s*lamp|lamp|lantern|light)\b/i.test(clean)) return 'lamp';
  if (/\b(wind\s*chime|chime|tree|leaves|canopy)\b/i.test(clean)) return 'tree';
  if (/\b(puddle|paper\s*boat|boat|splash)\b/i.test(clean)) return 'puddle';
  if (/\b(sprout|plant|seedling|flower|water\s+the)\b/i.test(clean)) return 'sprout';
  if (/\b(book|books|notebook|notebooks|sketchbook|pencil\s*stack)\b/i.test(clean)) return 'books';
  if (/\b(the\s+sun|sun|poke\s+sun|wave\s+at\s+sun)\b/i.test(clean)) return 'sun';
  if (/\b(mailbox|postbox|mail|letters?)\b/i.test(clean)) return 'mailbox';
  return null;
}

function matchTimeOfDay(clean: string): TimeOfDay | null {
  if (/\b(dusk|twilight|night|nighttime|evening|dark\s*sky|bedtime|good\s*night)\b/i.test(clean)) {
    return 'twilight';
  }
  if (/\b(mist|misty|morning|fog|foggy|pale\s*sky)\b/i.test(clean)) {
    return 'morning';
  }
  if (/\b(paper\s*sky|paper\s*mode|daytime|day\s*mode|bright\s*sky|sunny|golden|back\s+to\s+paper)\b/i.test(clean)) {
    return 'golden';
  }
  return null;
}

function matchWeather(clean: string): GardenWeather | null {
  if (/\b(stop\s+rain|no\s+rain|clear\s+weather|quiet\s+sky|quiet\s+weather|calm\s+weather|breeze)\b/i.test(clean)) {
    return 'breeze';
  }
  if (/\b(rain|raining|rainy|drizzle|drizzling)\b/i.test(clean)) {
    return 'drizzle';
  }
  if (/\b(flecks|petals|snow|floating\s+paper|paper\s+bits)\b/i.test(clean)) {
    return 'petals';
  }
  return null;
}

function matchHairColor(clean: string): HairColorId | null {
  if (!/\b(hair|bob)\b/i.test(clean)) return null;
  if (/\b(midnight|navy|indigo|blue|dark\s*blue)\b/i.test(clean)) return 'midnight';
  if (/\b(honey|blonde|blond|gold|golden|yellow)\b/i.test(clean)) return 'honey';
  if (/\b(auburn|red|ginger|orange|copper)\b/i.test(clean)) return 'auburn';
  if (/\b(espresso|black|ink|charcoal)\b/i.test(clean)) return 'espresso';
  if (/\b(walnut|brown|chestnut)\b/i.test(clean)) return 'walnut';
  return null;
}

function matchOutfitTheme(clean: string): OutfitThemeId | null {
  if (!/\b(outfit|cloak|dress|clothes|coat|wear)\b/i.test(clean)) return null;
  if (/\b(sage|green|moss|meadow)\b/i.test(clean)) return 'sage';
  if (/\b(terracotta|red|rust|clay|crimson|warm)\b/i.test(clean)) return 'terracotta';
  if (/\b(cobalt|navy|blue|indigo|default)\b/i.test(clean)) return 'cobalt';
  if (/\b(plum|purple|violet|berry|lavender)\b/i.test(clean)) return 'plum';
  return null;
}

/**
 * Fast, zero-LLM deterministic action router for common world/character/toy commands.
 * Returns a multi-step CompanionResponse when the intent is clear, or `null` to
 * pass open-ended conversation, creative sketching, and games to the LLM.
 */
export function tryResolveLocalIntent(
  rawInput: string,
  ctx: LocalRouterContext,
): CompanionResponse | null {
  const clean = rawInput.trim();
  if (shouldPassThroughToLlm(clean)) return null;

  const lower = clean.toLowerCase();

  // 1. Write a note into the mailbox: "leave a note saying ...", "write a note: ..."
  const noteMatch = clean.match(
    /(?:leave|write|put|drop|slip|send)\s+(?:a\s+)?(?:small\s+)?(?:note|letter|message)(?:\s+in\s+(?:the\s+)?mailbox)?(?:\s+(?:saying|that\s+says))?[:\s]+"?([^"]+)"?$/i,
  );
  if (noteMatch && noteMatch[1]?.trim().length >= 2) {
    const note = noteMatch[1].trim().slice(0, 120);
    return {
      mood: 'happy',
      steps: [
        { type: 'write_mailbox_note', note },
        {
          type: 'speak',
          text: pickLine('mail_write', [
            'okay! i folded it neat and tucked it inside.',
            'done! it’s waiting in the little tin box now.',
            'i slipped your note inside... clink!',
          ]),
          emotion: 'happy',
        },
      ],
    };
  }

  // 2. Sticky note with text
  const stickyMatch = clean.match(
    /(?:sticky\s*note|paper\s*note)(?:\s+(?:saying|that\s+says))?[:\s]+"?([^"]+)"?$/i,
  );
  if (stickyMatch && stickyMatch[1]?.trim().length >= 1) {
    const noteText = stickyMatch[1].trim().slice(0, 80);
    return {
      mood: 'happy',
      steps: [
        { type: 'spawn_prop', propKind: 'sticky_note', noteText },
        {
          type: 'speak',
          text: 'i stuck the little paper note right here!',
          emotion: 'happy',
        },
      ],
    };
  }

  // 3. Canvas template stamps & clearing
  if (
    /\b(stamp|set\s*up|make|start|new|draw)\b/i.test(lower) &&
    /\b(grid|tic[\s-]*tac[\s-]*toe|tictactoe|3x3)\b/i.test(lower)
  ) {
    const canvas: CanvasTarget = /\beasel\b/i.test(lower) ? 'easel' : 'floor';
    return {
      mood: 'curious',
      steps: [
        { type: 'stamp_template', canvas, template: 'grid' },
        { type: 'look_at', target: 'scan_floor', ms: 650 },
        {
          type: 'speak',
          text: pickLine('stamp_grid', [
            'ooh, lines! okay, you can go first.',
            'i stamped the little grid... wait, how do we win again?',
            'ready! draw an x or an o whenever you want.',
          ]),
          emotion: 'curious',
        },
      ],
    };
  }

  if (/\b(hangman)\b/i.test(lower) && /\b(stamp|set\s*up|make|new|start|draw)\b/i.test(lower)) {
    const canvas: CanvasTarget = /\bfloor\b/i.test(lower) ? 'floor' : 'easel';
    return {
      mood: 'curious',
      steps: [
        { type: 'stamp_template', canvas, template: 'hangman' },
        {
          type: 'speak',
          text: 'okay! i drew the little stand... wait, what word are we doing?',
          emotion: 'curious',
        },
      ],
    };
  }

  if (/\b(stamp|draw)\b/i.test(lower) && /\b(star\s*dots?|star\s*template)\b/i.test(lower)) {
    const canvas: CanvasTarget = /\beasel\b/i.test(lower) ? 'easel' : 'floor';
    return {
      mood: 'happy',
      steps: [
        { type: 'stamp_template', canvas, template: 'star' },
        {
          type: 'speak',
          text: 'tiny dots! want to connect them into a star?',
          emotion: 'happy',
        },
      ],
    };
  }

  if (
    /\b(clear|erase|wipe|blank|clean)\b/i.test(lower) &&
    /\b(floor|board|canvas|easel|drawing|paper|sheet)\b/i.test(lower)
  ) {
    const canvas: CanvasTarget = /\beasel\b/i.test(lower) ? 'easel' : 'floor';
    return {
      mood: 'neutral',
      steps: [
        { type: 'stamp_template', canvas, template: 'blank' },
        {
          type: 'speak',
          text: pickLine('stamp_blank', [
            'all clean! fresh blank paper again.',
            'poof... empty white sheet now.',
          ]),
          emotion: 'neutral',
        },
      ],
    };
  }

  // 4. Hat / beret toggle or set
  if (/\b(hat|beret)\b/i.test(lower)) {
    let nextHat = !ctx.wearHat;
    if (/\b(put\s+on|wear|on)\b/i.test(lower) && !/\b(off|remove|take\s+off|no)\b/i.test(lower)) {
      nextHat = true;
    } else if (/\b(take\s+off|remove|off|no\s+hat|without)\b/i.test(lower)) {
      nextHat = false;
    }
    return {
      mood: nextHat ? 'happy' : 'curious',
      steps: [
        { type: 'change_appearance', wearHat: nextHat },
        { type: 'emote', emotion: nextHat ? 'happy' : 'curious', gesture: nextHat ? 'hop' : 'tilt' },
        {
          type: 'speak',
          text: nextHat
            ? pickLine('hat_on', [
                'ta-da! is it straight or a little crooked?',
                'ooh, my hat! it feels cozy on top.',
              ])
            : pickLine('hat_off', [
                'pop! my hair feels lighter now.',
                'okay, hat off. did my bangs get messy?',
              ]),
          emotion: nextHat ? 'happy' : 'curious',
        },
      ],
    };
  }

  // 5. Hair color or outfit theme change
  const hairColor = matchHairColor(lower);
  const outfitTheme = matchOutfitTheme(lower);
  if (hairColor || outfitTheme) {
    return {
      mood: 'happy',
      steps: [
        {
          type: 'change_appearance',
          ...(hairColor ? { hairColor } : {}),
          ...(outfitTheme ? { outfitTheme } : {}),
        },
        { type: 'emote', emotion: 'happy', gesture: 'spin' },
        {
          type: 'speak',
          text: pickLine('style_change', [
            'spin! ooh, do i look different?',
            'hehe, new colors! i feel fancy.',
          ]),
          emotion: 'happy',
        },
      ],
    };
  }

  // 6. Atmosphere & weather shifts (when explicitly asked to change sky/mood/weather)
  const wantedTime = matchTimeOfDay(lower);
  const wantedWeather = matchWeather(lower);
  const isAtmosphereCommand =
    (wantedTime || wantedWeather) &&
    (/\b(make|set|switch|change|turn|go|want|start|stop|let\s+it|back\s+to|good\s*night)\b/i.test(
      lower,
    ) ||
      clean.split(/\s+/).length <= 3);

  if (isAtmosphereCommand && (wantedTime || wantedWeather)) {
    const mood: CompanionMood =
      wantedTime === 'twilight'
        ? 'sleepy'
        : wantedWeather === 'drizzle'
          ? 'sad'
          : wantedWeather === 'petals'
            ? 'happy'
            : 'curious';

    const line =
      wantedTime === 'twilight'
        ? pickLine('atmo_dusk', [
            'oh... the paper went all quiet and dusk-colored.',
            'good night, little sun. should we light the lamp?',
          ])
        : wantedTime === 'morning'
          ? pickLine('atmo_mist', [
              'soft pale mist... everything looks sleepy.',
              'ooh, misty sky. it’s cool in here.',
            ])
          : wantedTime === 'golden'
            ? pickLine('atmo_paper', [
                'bright white paper again! hello, sky.',
                'oh, it’s bright again. i can see everything.',
              ])
            : wantedWeather === 'drizzle'
              ? pickLine('atmo_rain', [
                  'plink... thin ink rain. i like the sound.',
                  'tiny rain lines... good thing i have a cloak.',
                ])
              : wantedWeather === 'petals'
                ? pickLine('atmo_flecks', [
                    'ooh! little paper flecks floating down.',
                    'look up—they drift so slow.',
                  ])
                : pickLine('atmo_quiet', [
                    'all quiet again. just a soft breeze.',
                    'shh... calm paper sky.',
                  ]);

    return {
      mood,
      steps: [
        { type: 'look_at', target: 'sky', ms: 420 },
        {
          type: 'set_atmosphere',
          ...(wantedTime ? { timeOfDay: wantedTime } : {}),
          ...(wantedWeather ? { weather: wantedWeather } : {}),
        },
        { type: 'speak', text: line, emotion: mood },
      ],
    };
  }

  // 7. Landmark interactions
  const landmark = matchLandmark(lower);
  if (landmark) {
    const landmarkResponses: Record<
      LandmarkTarget,
      { mood: CompanionMood; lines: readonly string[] }
    > = {
      lamp: {
        mood: ctx.lanternBoosted ? 'curious' : 'happy',
        lines: ctx.lanternBoosted
          ? [
              'click... okay, lamp off. back to quiet shadows.',
              'i dimmed the streetlamp for you.',
            ]
          : [
              'click! oh!! it’s so warm and buttery-yellow.',
              'i lit the streetlamp... now it feels cozy.',
            ],
      },
      tree: {
        mood: 'happy',
        lines: [
          'ting-ling! the little shiny tubes sang when i shook it.',
          'shake, shake... ooh, the chimes sound like rain.',
        ],
      },
      puddle: {
        mood: 'happy',
        lines: [
          'splash! look at the little paper boat bobbing!',
          'i nudged the boat... don’t sink, tiny boat.',
        ],
      },
      sprout: {
        mood: 'happy',
        lines: [
          'drip, drip... grow big, little sprout!',
          'i watered the tiny plant. wait—did it get taller?',
        ],
      },
      books: {
        mood: 'curious',
        lines: [
          'flip, flip... lots of blank pages waiting for doodles.',
          'i peeked at the notebooks. the pink ribbon is still there.',
        ],
      },
      sun: {
        mood: 'happy',
        lines: [
          'hi, wobbly sun! ...he’s just smiling up there.',
          'boop! it’s too high to reach, so i waved instead.',
        ],
      },
      mailbox: {
        mood: 'curious',
        lines:
          ctx.mailboxLetters.length > 0
            ? [
                `clink! the newest note says: "${ctx.mailboxLetters[ctx.mailboxLetters.length - 1].slice(0, 48)}"`,
                `there are ${ctx.mailboxLetters.length} little notes tucked inside!`,
              ]
            : ['clink... it’s empty right now. want to leave me a note?'],
      },
    };

    const meta = landmarkResponses[landmark];
    return {
      mood: meta.mood,
      steps: [
        ...(landmark === 'sun'
          ? [{ type: 'look_at' as const, target: 'sky', ms: 450 }]
          : []),
        { type: 'interact_landmark', landmark },
        {
          type: 'speak',
          text: pickLine(`lm_${landmark}`, meta.lines),
          emotion: meta.mood,
        },
      ],
    };
  }

  // 8. Built-in toys (spawn or interact)
  for (const pat of PROP_PATTERNS) {
    if (pat.match.test(lower)) {
      const wantsNew = /\b(another|new|more|spawn|bring\s+out|give\s+me|drop)\b/i.test(
        lower,
      );
      const existing = ctx.props.find((p) => p.kind === pat.kind);
      if (existing && !wantsNew) {
        return {
          mood: pat.mood,
          steps: [
            { type: 'move_to', target: existing.id },
            {
              type: 'interact_prop',
              propId: existing.id,
              interaction: pat.interaction,
            },
            {
              type: 'speak',
              text: pickLine(`use_${pat.kind}`, pat.useLines),
              emotion: pat.mood,
            },
          ],
        };
      }
      return {
        mood: pat.mood,
        steps: [
          { type: 'spawn_prop', propKind: pat.kind },
          {
            type: 'speak',
            text: pickLine(`spawn_${pat.kind}`, pat.spawnLines),
            emotion: pat.mood,
          },
        ],
      };
    }
  }

  // 9. Movement & Bench
  if (/\b(sit|bench|rest)\b/i.test(lower) && clean.split(/\s+/).length <= 7) {
    return {
      mood: 'sad',
      steps: [
        { type: 'move_to', target: 'bench' },
        { type: 'look_at', target: 'survey_world', ms: 700 },
        {
          type: 'speak',
          text: pickLine('bench_sit', [
            'okay... my feet dangle from up here.',
            'it’s nice sitting here. ...and you and me.',
            'sitting on the bench. want to just look around?',
          ]),
          emotion: 'neutral',
        },
      ],
    };
  }

  if (/\b(go\s+to|walk\s+to|come\s+to|head\s+to)\b/i.test(lower)) {
    if (/\beasel\b/i.test(lower)) {
      return {
        mood: 'curious',
        steps: [
          { type: 'move_to', target: 'easel' },
          {
            type: 'speak',
            text: 'okay, i’m at the easel! should we draw something?',
            emotion: 'curious',
          },
        ],
      };
    }
    if (/\b(center|middle|here)\b/i.test(lower)) {
      return {
        mood: 'happy',
        steps: [
          { type: 'move_to', target: 'center' },
          { type: 'look_at', target: 'user', ms: 400 },
          {
            type: 'speak',
            text: 'here i am! what should we do?',
            emotion: 'happy',
          },
        ],
      };
    }
    if (/\bfloor\b/i.test(lower)) {
      return {
        mood: 'curious',
        steps: [
          { type: 'move_to', target: 'floor' },
          { type: 'look_at', target: 'floor', ms: 400 },
          {
            type: 'speak',
            text: 'i’m by the floor paper. want to doodle?',
            emotion: 'curious',
          },
        ],
      };
    }
  }

  // 10. Look around / survey world
  if (/\b(look\s+around|survey|look\s+at\s+the\s+sky|look\s+up)\b/i.test(lower)) {
    const isSky = /\b(sky|up)\b/i.test(lower);
    return {
      mood: 'curious',
      steps: [
        { type: 'look_at', target: isSky ? 'sky' : 'survey_world', ms: 900 },
        {
          type: 'speak',
          text: isSky
            ? 'big quiet paper sky... two little clouds drifting.'
            : 'tree, lamp, bench, boat, books... and you!',
          emotion: 'curious',
        },
      ],
    };
  }

  // 11. Quick playful gestures
  if (/^(wave|say\s+hi|hi|hello|hey|yo|hi\s+mi|hello\s+mi|hey\s+mi)[!.\s?]*$/i.test(clean)) {
    return {
      mood: 'happy',
      steps: [
        { type: 'look_at', target: 'user', ms: 350 },
        { type: 'emote', emotion: 'happy', gesture: 'wave' },
        {
          type: 'speak',
          text: pickLine('greet', [
            'oh! hi! i’m glad you’re here.',
            'hi!! want to play or look at something?',
            'hello! i was just watching the paper clouds.',
          ]),
          emotion: 'happy',
        },
      ],
    };
  }

  if (/^(spin|twirl|dance|do\s+a\s+spin|do\s+a\s+twirl)[!.\s?]*$/i.test(clean)) {
    return {
      mood: 'happy',
      steps: [
        { type: 'emote', emotion: 'happy', gesture: 'spin' },
        {
          type: 'speak',
          text: pickLine('spin', [
            'wheee! whoa, my cloak spun around!',
            'twirl! ...okay, tiny bit dizzy now.',
          ]),
          emotion: 'happy',
        },
      ],
    };
  }

  if (/^(jump|hop|bounce)[!.\s?]*$/i.test(clean)) {
    return {
      mood: 'happy',
      steps: [
        { type: 'emote', emotion: 'happy', gesture: 'hop' },
        {
          type: 'speak',
          text: pickLine('hop', [
            'boing! did you see how high i got?',
            'hop!! tiny feet, big bounce.',
          ]),
          emotion: 'happy',
        },
      ],
    };
  }

  return null;
}
