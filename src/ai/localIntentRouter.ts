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
            text: '...here.',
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
            text: '...by the paper.',
            emotion: 'curious',
          },
        ],
      };
    }
  }

  // 10. Quick playful gestures (Note: look around / look up / look at ground are routed via live SpatialQueryIntent!)
  if (/^(wave|say\s+hi|hi|hello|hey|yo|hi\s+mi|hello\s+mi|hey\s+mi)[!.\s?]*$/i.test(clean)) {
    return {
      mood: 'happy',
      steps: [
        { type: 'look_at', target: 'user', ms: 350 },
        { type: 'emote', emotion: 'happy', gesture: 'wave' },
        {
          type: 'speak',
          text: pickLine('greet', [
            '...hi.',
            '...oh. hey.',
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

// =============================================================================
// Intent-First Local Parsers (Run BEFORE Cloud Gemini / Fallback in actionRunner)
// =============================================================================

export type ConversationalTeachIntent =
  | { kind: 'teach_drawing'; label: string }
  | { kind: 'teach_nickname'; targetPhrase: string; nickname: string }
  | { kind: 'teach_fact'; factText: string };

export interface DrawRequestIntent {
  requestedConcept: string;
  targetCanvas: CanvasTarget;
}

export type SpatialQueryIntent =
  | { kind: 'look_ground' }
  | { kind: 'what_is_near'; direction: 'all' | 'behind' | 'up' }
  | { kind: 'inspect_object'; targetPhrase: string; isFindQuery: boolean }
  | { kind: 'inspect_drawing'; targetCanvas?: CanvasTarget; hint?: string }
  | { kind: 'go_to_semantic'; targetPhrase: string; sitAfter?: boolean };

/**
 * Parses natural conversational teaching turns:
 * - "that's a heart" / "i drew a cat" / "this is a butterfly" / "it's a star"
 * - "call the tree Barnaby" / "name the carousel Pip" / "the red spinny thing is a carousel"
 * - "remember that I like rain" / "remember my favorite color is blue"
 */
export function parseConversationalTeachIntent(
  rawInput: string,
  hasActiveDrawing: boolean,
): ConversationalTeachIntent | null {
  const clean = rawInput.trim();
  if (!clean || clean.length > 160) return null;

  // 1. "remember that ..." / "don't forget that ..."
  const factMatch = clean.match(
    /^(?:please\s+)?(?:remember(?:\s+that)?|don'?t\s+forget(?:\s+that)?|keep\s+in\s+mind(?:\s+that)?)\s+(.{3,140})$/i,
  );
  if (factMatch && factMatch[1]) {
    const factText = factMatch[1].trim().replace(/[.!]+$/, '');
    if (factText.length >= 3) {
      return { kind: 'teach_fact', factText };
    }
  }

  // 2. "call the <object> <nickname>" / "name the <object> <nickname>" / "let's call the <object> <nickname>"
  const nickMatch = clean.match(
    /^(?:let'?s\s+|please\s+|can\s+we\s+|you\s+can\s+)?(?:call|name)\s+(?:the\s+|that\s+|this\s+|my\s+)?([a-z0-9\s-]{2,36}?)\s+(?:as\s+)?["“]?([a-z0-9][a-z0-9\s'-]{0,28})["”]?[.!?]*$/i,
  );
  if (nickMatch && nickMatch[1] && nickMatch[2]) {
    const targetPhrase = nickMatch[1].trim();
    const nickname = nickMatch[2].trim();
    // Avoid capturing "call me X" or "call it a day"
    if (
      !/^(me|it|that|this)$/i.test(targetPhrase) &&
      nickname.length >= 2 &&
      !/^(a\s+day|back|later|now)$/i.test(nickname)
    ) {
      return { kind: 'teach_nickname', targetPhrase, nickname };
    }
  }

  // 3. "the <description> is called <name>" / "the <description> is a <name>"
  const descMatch = clean.match(
    /^the\s+([a-z0-9\s-]{3,42}?)\s+is\s+(?:called\s+|named\s+|actually\s+a\s+|a\s+|an\s+)["“]?([a-z0-9][a-z0-9\s'-]{1,28})["”]?[.!?]*$/i,
  );
  if (descMatch && descMatch[1] && descMatch[2]) {
    const targetPhrase = descMatch[1].trim();
    const nickname = descMatch[2].trim();
    // Ignore simple state observations like "the sky is blue" / "the weather is nice"
    if (!/^(sky|weather|day|night|world|paper|mood|time)$/i.test(targetPhrase)) {
      return { kind: 'teach_nickname', targetPhrase, nickname };
    }
  }

  // 4. Teaching what the current drawing is: "that's a heart", "it's a cat", "i drew a butterfly", "this drawing is a flower"
  if (hasActiveDrawing) {
    const hasExplicitDrawingPhrase = /\b(drawing|doodle|sketch|i\s+drew)\b/i.test(clean);
    const startsWithNegation = /^(?:no|nah|nope)\b/i.test(clean);
    // Never hijack conversational negations like "no, it's something else" during games unless the user explicitly mentions a drawing
    if (hasExplicitDrawingPhrase || !startsWithNegation) {
      const drawTeachMatch = clean.match(
        /^(?:no,?\s*|actually,?\s*|nope,?\s*)?(?:that'?s|that\s+is|this\s+is|this\s+(?:drawing|doodle|sketch)\s+is|it'?s|it\s+is|i\s+drew)\s+(?:a|an|my|the)?\s*([a-z0-9][a-z0-9\s-]{1,26})[.!?]*$/i,
      );
      if (drawTeachMatch && drawTeachMatch[1]) {
        const label = drawTeachMatch[1]
          .trim()
          .replace(/\b(on\s+the\s+(?:floor|easel)|for\s+you|right\s+here)\b/gi, '')
          .trim();
        const stopWords =
          /^(cute|nice|cool|good|great|awesome|funny|weird|silly|pretty|fine|okay|ok|bad|messy|wrong|right|true|false|nothing|something|something\s+else|anything|anything\s+else|everything|else|different|another|another\s+one|not\s+that|not\s+it|hard|tricky|easy|close|closer|warmer|colder|mine|yours|here|there|word|the\s+word|game|the\s+game|so\s+cute|kind\s+of|sort\s+of)$/i;
        const vagueContainsRe = /\b(something|anything|nothing|else|not|actually|just|still|already|maybe|really|word|guess)\b/i;
        if (
          label.length >= 2 &&
          !stopWords.test(label) &&
          (hasExplicitDrawingPhrase || !vagueContainsRe.test(label)) &&
          !clean.endsWith('?')
        ) {
          return { kind: 'teach_drawing', label };
        }
      }
    }
  }

  return null;
}

/**
 * Parses natural drawing requests:
 * "draw a heart", "draw me a cat", "can you draw a butterfly", "sketch a unicorn on the easel", "paint a flower"
 */
export function parseDrawRequestIntent(
  rawInput: string,
  defaultCanvas: CanvasTarget = 'floor',
): DrawRequestIntent | null {
  const clean = rawInput.trim();
  if (!clean || clean.length > 120) return null;
  // Don't hijack tic-tac-toe grid requests
  if (/\b(tic[\s-]*tac[\s-]*toe|tictactoe|grid|3x3|hangman)\b/i.test(clean)) return null;

  const targetCanvas: CanvasTarget = /\beasel\b/i.test(clean)
    ? 'easel'
    : /\bfloor\b/i.test(clean)
      ? 'floor'
      : defaultCanvas;

  const m = clean.match(
    /^(?:please\s+|hey\s+mi,?\s+|mi,?\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+)?(?:draw|sketch|doodle|paint)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+|some\s+|another\s+)?([a-z0-9][a-z0-9\s-]{1,34}?)(?:\s+(?:on\s+the\s+(?:floor|easel)|for\s+me|please|here))?[!?.\s]*$/i,
  );
  if (!m || !m[1]) return null;

  const requestedConcept = m[1]
    .trim()
    .replace(/\b(on\s+the\s+(?:floor|easel)|for\s+me|please)\b/gi, '')
    .trim();

  if (!requestedConcept || /^(something|anything|whatever)$/i.test(requestedConcept)) {
    return { requestedConcept: 'something', targetCanvas };
  }
  return { requestedConcept, targetCanvas };
}

/**
 * Detects multi-clause or conversational sentences that mention looking somewhere
 * as part of a larger thought (e.g. "well look behind you, you can play the carousel
 * then it won't be quiet anymore") so they NEVER get hijacked into a premade sensor dump!
 */
export function isConversationalSpatialSentence(rawInput: string): boolean {
  const clean = rawInput.trim();
  if (!clean) return false;
  const wordCount = clean.split(/\s+/).filter(Boolean).length;
  if (wordCount > 8) return true;
  if (/[,;—–]/.test(clean) && wordCount >= 5) return true;
  if (
    /\b(then|because|since|so\s+that|anymore|instead|you\s+can|you\s+could|should\s+play|play\s+the|wind\s+the|spin\s+the|turn\s+on|quiet|silence|music|lonely|bored|remember|feel|think|why|maybe)\b/i.test(
      clean,
    )
  ) {
    return true;
  }
  return false;
}

/**
 * Extracts a lightweight physical head-turn / gaze cue from ANY conversational sentence
 * (without hijacking the turn away from the LLM!).
 */
export function extractDirectionalGazeCue(
  rawInput: string,
): { direction: 'behind' | 'up' | 'ground' | 'around' } | null {
  const lower = rawInput.trim().toLowerCase();
  if (!lower) return null;
  if (/\b(behind\s+you|turn\s+around|back\s+there)\b/.test(lower)) {
    return { direction: 'behind' };
  }
  if (/\b(look\s+up|up\s+there|in\s+the\s+sky|above\s+you)\b/.test(lower)) {
    return { direction: 'up' };
  }
  if (/\b(look\s+down|at\s+the\s+(?:ground|floor)|by\s+your\s+feet|under\s+your\s+feet)\b/.test(lower)) {
    return { direction: 'ground' };
  }
  if (/\b(look\s+around|around\s+you)\b/.test(lower)) {
    return { direction: 'around' };
  }
  return null;
}

/**
 * Parses bare standalone egocentric 3D spatial queries and semantic landmark/drawing actions.
 * Multi-clause conversational sentences (e.g. "well look behind you, you can play the carousel
 * then it won't be quiet anymore") return null here so the full LLM / dialogue brain answers
 * with full conversation memory instead of a premade sensor dump!
 */
export function parseSpatialQueryIntent(rawInput: string): SpatialQueryIntent | null {
  const clean = rawInput.trim();
  if (!clean || clean.length > 140) return null;
  const lower = clean.toLowerCase();

  // 1. Inspecting the user's drawing explicitly (always scans the real 2D canvas bitmap)
  if (
    /\b(look\s+at\s+(?:what\s+i\s+drew|my\s+drawing|my\s+doodle|the\s+drawing|the\s+sketch)|what\s+did\s+i\s+draw|guess\s+what\s+i\s+drew|check\s+(?:out\s+)?(?:what\s+i\s+drew|my\s+drawing|the\s+[a-z0-9\s-]{2,20}\s+i\s+drew))\b/i.test(
      lower,
    )
  ) {
    const targetCanvas: CanvasTarget | undefined = /\b(easel|board|sketchpad|canvas)\b/i.test(lower)
      ? 'easel'
      : /\bfloor\b/i.test(lower)
        ? 'floor'
        : undefined;
    return { kind: 'inspect_drawing', targetCanvas, hint: clean };
  }

  // Never hijack multi-clause conversational sentences into bare spatial telemetry shortcuts!
  if (isConversationalSpatialSentence(clean)) {
    return null;
  }

  // 2. Look at ground / feet / floor ("look at the ground", "what is on the ground", "what's under you", "what's by your feet")
  if (
    /\b(look\s+(?:at\s+the\s+|down\s+at\s+the\s+)?(?:ground|floor)|look\s+down(?:\s+at\s+(?:your\s+)?feet)?|look\s+at\s+(?:your\s+)?feet|what(?:'s| is)\s+(?:on\s+the\s+(?:ground|floor)|under\s+(?:you|your\s+feet)|by\s+your\s+feet|at\s+your\s+feet|down\s+there))\b/i.test(
      lower,
    )
  ) {
    return { kind: 'look_ground' };
  }

  // 3. What's on the board / easel / canvas / sketchpad / painting?
  const onBoardMatch = clean.match(
    /\b(?:what(?:'s| is|\s+do\s+you\s+see|\s+can\s+you\s+see)|is\s+(?:there\s+)?anything|anything)\s+(?:drawn\s+)?on\s+(?:the\s+)?(drawing\s+board|board|easel|canvas|sketchpad|painting)\b/i,
  );
  if (onBoardMatch && onBoardMatch[1]) {
    return { kind: 'inspect_object', targetPhrase: onBoardMatch[1].trim(), isFindQuery: false };
  }
  const lookBoardMatch = clean.match(
    /\b(?:look\s+at|check(?:\s+out)?|read|inspect|see)\s+(?:the\s+|that\s+|this\s+)?(drawing\s+board|board|easel|canvas|sketchpad|painting)\b/i,
  );
  if (lookBoardMatch && lookBoardMatch[1]) {
    return { kind: 'inspect_object', targetPhrase: lookBoardMatch[1].trim(), isFindQuery: false };
  }

  // 4. Bare directional / egocentric awareness queries (behind, up/sky, look around / what do you see)
  if (
    /^(?:please\s+|hey\s+(?:mi|yumi),?\s+|(?:mi|yumi),?\s+)?(what(?:'s| is)\s+behind\s+you|look\s+behind\s+you|anything\s+behind\s+you)[.!?\s]*$/i.test(
      lower,
    )
  ) {
    return { kind: 'what_is_near', direction: 'behind' };
  }
  if (
    /^(?:please\s+|hey\s+(?:mi|yumi),?\s+|(?:mi|yumi),?\s+)?(look\s+up|look\s+at\s+the\s+sky|what(?:'s| is)\s+(?:up\s+there|in\s+the\s+sky|above\s+you))[.!?\s]*$/i.test(
      lower,
    )
  ) {
    return { kind: 'what_is_near', direction: 'up' };
  }
  if (
    /^(?:please\s+|hey\s+(?:mi|yumi),?\s+|(?:mi|yumi),?\s+)?(what(?:'s| is)\s+(?:near|around|next\s+to|close\s+to|in\s+front\s+of)\s+you|what\s+(?:do|can)\s+you\s+see|where\s+are\s+you|look\s+around(?:\s+and\s+tell)?)[.!?\s]*$/i.test(
      lower,
    )
  ) {
    return { kind: 'what_is_near', direction: 'all' };
  }

  // 5. Find specific object ("where is the carousel?", "where's the ball?", "find the tree")
  const findMatch = clean.match(
    /^(?:please\s+|hey\s+mi,?\s+|mi,?\s+)?(?:where(?:'s|\s+is|\s+are)|can\s+you\s+find|find)\s+(?:the\s+|my\s+|that\s+)?(.{2,44}?)[.!?\s]*$/i,
  );
  if (findMatch && findMatch[1]) {
    const phrase = findMatch[1].trim().replace(/[.!?]+$/, '').trim();
    if (phrase.length >= 2 && !/^(you|i|we|this|it)$/i.test(phrase)) {
      return { kind: 'inspect_object', targetPhrase: phrase, isFindQuery: true };
    }
  }

  // 6. Inspect specific object ("look at the board", "look at the tree", "check the ball", "check out the carousel")
  const inspectMatch = clean.match(
    /^(?:please\s+|hey\s+mi,?\s+|mi,?\s+)?(?:can\s+you\s+)?(?:look\s+at|check\s+out|check|inspect)\s+(?:the\s+|that\s+|this\s+)?(.{2,48}?)[.!?\s]*$/i,
  );
  if (inspectMatch && inspectMatch[1]) {
    const phrase = inspectMatch[1].trim().replace(/[.!?]+$/, '').trim();
    if (phrase.length >= 2 && !/^(me|you|that|this|it)$/i.test(phrase)) {
      return { kind: 'inspect_object', targetPhrase: phrase, isFindQuery: false };
    }
  }

  // 7. Semantic navigation / sit under lantern roof / go to <description>
  const sitMatch = clean.match(
    /^(?:please\s+)?(?:go\s+)?sit\s+(?:down\s+)?(?:under|by|near|at|on)\s+(?:the\s+)?(.{2,44}?)[.!?\s]*$/i,
  );
  if (sitMatch && sitMatch[1]) {
    const phrase = sitMatch[1].trim().replace(/[.!?]+$/, '').trim();
    if (phrase.length >= 2) {
      return { kind: 'go_to_semantic', targetPhrase: phrase, sitAfter: true };
    }
  }

  const goMatch = clean.match(
    /^(?:please\s+)?(?:go\s+(?:look\s+at|check\s+out|check|visit|see|to)|walk\s+(?:over\s+)?to|head\s+(?:over\s+)?to)\s+(?:the\s+)?(.{2,48}?)[.!?\s]*$/i,
  );
  if (goMatch && goMatch[1]) {
    const phrase = goMatch[1].trim().replace(/[.!?]+$/, '').trim();
    if (phrase.length >= 2 && !/^(me|you|that|this|it)$/i.test(phrase)) {
      return { kind: 'go_to_semantic', targetPhrase: phrase, sitAfter: false };
    }
  }

  return null;
}

