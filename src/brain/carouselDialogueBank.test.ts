import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  CAROUSEL_DIALOGUE_REGISTRY,
  getCarouselDialogueBankStats,
  pickCarouselActivityBundle,
  pickCarouselTouchBundle,
  type CarouselDialogueActivity,
  type CarouselDialogueMood,
} from './carouselDialogueBank';
import {
  CarouselYumiNet,
  resetCarouselDialogueHistory,
  synthesizeCarouselYumiReply,
} from './carouselYumiNet';
import { MiBuiltInCortex } from './miBuiltInCortex';
import { carouselStore } from '../store/carouselStore';
import { worldStore } from '../store/worldStore';
import { resetDialogueHistory } from './miDialogueBank';
import { INITIAL_USER_AVATAR_PRESENCE } from '../character/userAvatarPresence';

const ALL_MOODS: readonly CarouselDialogueMood[] = [
  'neutral',
  'curious',
  'happy',
  'smug',
  'annoyed',
  'sad',
  'sleepy',
  'surprised',
];

const FORBIDDEN_PATTERN =
  /\b(ko-?fi|planted\s+by|meadow|atelier|pinwheel|puddle|potted\s+sprout|storybook|picnic\s+blanket|wind\s+chimes?|telescope|streetlamp)\b/i;

describe('CarouselDialogueBank — 1,000+ Mood- & Expression-Synced Project Carousel Dialogues', () => {
  it('contains strictly >= 1,000 genuinely unique lowercase Yumi lines across all activities & moods with ZERO Ko-fi/flower-name/legacy leaks', () => {
    const stats = getCarouselDialogueBankStats();
    assert.ok(
      stats.uniqueCount >= 1000,
      `Expected >= 1,000 unique Project Carousel dialogues, got ${stats.uniqueCount}`,
    );
    assert.equal(stats.moodsPerActivity, 8);
    assert.ok(stats.activityCount >= 18, `Expected >= 18 activity categories, got ${stats.activityCount}`);

    for (const line of stats.allUniqueLines) {
      assert.equal(line, line.toLowerCase(), `Line must be strictly lowercase: "${line}"`);
      assert.ok(line.length >= 6, `Line too short: "${line}"`);
      assert.doesNotMatch(line, FORBIDDEN_PATTERN, `Forbidden word leaked in "${line}"`);
      assert.doesNotMatch(line, /@[a-z0-9_]+/i, `Username/flower-name handle leaked in "${line}"`);
    }
  });

  it('syncs every (activity, mood) bundle to valid facial expressions, hand postures, emotes, and gestures', () => {
    resetDialogueHistory();
    const activities = Object.keys(CAROUSEL_DIALOGUE_REGISTRY) as CarouselDialogueActivity[];
    for (const act of activities) {
      for (const mood of ALL_MOODS) {
        const b = pickCarouselActivityBundle(act, mood, {
          era: 'ep12_winter',
          butterfliesPresent: true,
          userName: 'Mina',
          prop: 'the lantern',
          pokeCount: 3,
        });
        assert.ok(b.text.length >= 4, `Empty bundle text for ${act}/${mood}`);
        assert.equal(b.text, b.text.toLowerCase());
        assert.ok(b.expression.length > 0);
        assert.ok(b.posture.length > 0);
        assert.ok(b.emoteCue.length > 0);
        assert.ok(b.gesture.length > 0);
        assert.ok(b.lingeringCategory.length > 0);
      }
    }

    // Touch escalation sync checks
    const poke1 = pickCarouselTouchBundle('poke', { tier: 1, pokeCount: 1 });
    assert.equal(poke1.mood, 'surprised');
    const poke4 = pickCarouselTouchBundle('poke', { tier: 4, pokeCount: 7 });
    assert.equal(poke4.mood, 'annoyed');
    assert.equal(poke4.heartsAllowed, false);
    const caressWarm = pickCarouselTouchBundle('caress', {});
    assert.equal(caressWarm.mood, 'happy');
    assert.equal(caressWarm.heartsAllowed, true);
  });

  it('respects butterfliesPresent=false, era=white_void, and zero consecutive repeats across 40 picks', () => {
    resetDialogueHistory();

    // butterfliesPresent === false must NEVER mention butterflies
    for (let i = 0; i < 20; i++) {
      const b = pickCarouselActivityBundle('butterflies', 'curious', {
        butterfliesPresent: false,
        era: 'ep12_winter',
      });
      assert.doesNotMatch(b.text, /butterfl/i, `Leaked butterfly mention when disabled: "${b.text}"`);
    }

    // white_void masks prop pools cleanly
    const voidBundle = pickCarouselActivityBundle('garden', 'happy', {
      era: 'white_void',
      butterfliesPresent: false,
    });
    assert.equal(voidBundle.mood, 'sad');
    assert.doesNotMatch(voidBundle.text, /crayon|flower|petal/i);

    // Zero consecutive repeats across 40 picks of chat_mood
    let prev = '';
    for (let i = 0; i < 40; i++) {
      const b = pickCarouselActivityBundle('chat_mood', ALL_MOODS[i % ALL_MOODS.length], {
        era: 'ep12_winter',
        seed: i * 13,
      });
      assert.notEqual(b.text, prev, `Consecutive repeat at iteration ${i}: "${b.text}"`);
      prev = b.text;
    }
  });

  it('restores full Legacy smartness in Project Carousel mode (auto-doodle recall, grudge continuity, choices, topic reasoning, avatar co-play)', () => {
    carouselStore.setEnabled(true);
    carouselStore.setEra('ep12_winter');
    resetCarouselDialogueHistory();

    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    const yumiNet = new CarouselYumiNet({ enablePersistence: false });

    // 1. Auto-doodle working memory recall
    const doodleRes = synthesizeCarouselYumiReply(
      {
        userText: 'what did you draw?',
        timeOfDay: 'morning',
        weather: 'breeze',
        lastAutoDoodle: { label: 'a sleepy cat', canvas: 'easel', at: Date.now() },
      },
      cortex,
      yumiNet,
    );
    assert.match(doodleRes.reply, /sleepy cat/);
    assert.match(doodleRes.reply, /easel/);

    // 2. Grudge continuity until apologized to
    const grumpyRes = synthesizeCarouselYumiReply(
      {
        userText: 'hey there',
        timeOfDay: 'morning',
        weather: 'breeze',
        grudgeScore: 0.72,
        recentPokeCount: 5,
      },
      cortex,
      yumiNet,
    );
    assert.equal(grumpyRes.mood, 'annoyed');
    assert.equal(grumpyRes.heartsAllowed, false);

    // 3. Choice reasoning ("winter or summer?")
    const choiceRes = synthesizeCarouselYumiReply(
      {
        userText: 'do you prefer winter or summer?',
        timeOfDay: 'morning',
        weather: 'breeze',
        grudgeScore: 0,
      },
      cortex,
      yumiNet,
    );
    assert.match(choiceRes.reply, /winter|summer/);

    // 4. Topic-aware conversation ("what do you think about constellations?")
    const topicRes = synthesizeCarouselYumiReply(
      {
        userText: 'what do you think about constellations?',
        timeOfDay: 'morning',
        weather: 'breeze',
        grudgeScore: 0,
      },
      cortex,
      yumiNet,
    );
    assert.match(topicRes.reply, /constellations/);

    // 5. Avatar co-play hug awareness
    const hugRes = synthesizeCarouselYumiReply(
      {
        userText: 'can i hug you?',
        timeOfDay: 'morning',
        weather: 'breeze',
        grudgeScore: 0,
        avatarPresence: {
          ...INITIAL_USER_AVATAR_PRESENCE,
          active: true,
          distanceToMi: 1.4,
          isFirstPerson: false,
          isMiLookingAtUser: true,
          recentHugCount: 0,
        },
      },
      cortex,
      yumiNet,
    );
    assert.equal(hugRes.handPose, 'hands_hug_embrace');
  });

  it('tracks live 3D spatial state, recent physical events, mirror/carousel state, multi-turn follow-ups, and Brain Observatory emotion sync', () => {
    carouselStore.setEnabled(true);
    carouselStore.setEra('ep12_winter');
    resetCarouselDialogueHistory();

    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    const yumiNet = new CarouselYumiNet({ enablePersistence: false });

    // 1. Live mirrorFallen awareness
    carouselStore.toggleMirrorFallen(true);
    const mirrorRes = synthesizeCarouselYumiReply(
      { userText: 'look in the mirror', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(mirrorRes.reply, /fell|tipped|flat|snow/);
    carouselStore.toggleMirrorFallen(false);

    // 2. Live recent physical event awareness
    worldStore.recordPhysicalEvent('[user knocked over the stack of halftone blocks]');
    const evtRes = synthesizeCarouselYumiReply(
      { userText: 'what did i just do?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(evtRes.reply, /blocks|knocked/);

    // 3. Live spatial awareness ("where are you?")
    worldStore.anim.position[0] = -1.2;
    worldStore.anim.position[2] = -0.9;
    const whereRes = synthesizeCarouselYumiReply(
      { userText: 'where are you?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(whereRes.reply, /carousel|gazebo|bench|lantern|near|standing/);

    // 4. Live !mail card reading
    carouselStore.deliverNewMail('Hope the snow stays gentle today!', '@stardust');
    const mailRes = synthesizeCarouselYumiReply(
      { userText: 'what does the letter say?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(mailRes.reply, /@stardust/);
    assert.match(mailRes.reply, /snow stays gentle/);
    carouselStore.openMailCard(null);

    // 5. True multi-turn conversational continuity ("why?" after mirror talk)
    worldStore.addTranscript('companion', "...that's not me. the mirror keeps copying my hat.");
    const followUpRes = synthesizeCarouselYumiReply(
      { userText: 'why?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(followUpRes.reply, /cop|hat|blink|staring|mirror/);

    // 6. Brain Observatory <-> Speech/Mood 1:1 sync when feeling lonely
    worldStore.anim.dominantEmotion = 'lonely';
    const lonelyFeelRes = synthesizeCarouselYumiReply(
      { userText: 'how do you feel?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(lonelyFeelRes.mood, 'sad');
    assert.notEqual(lonelyFeelRes.expressionPreset, 'happy');
    assert.notEqual(lonelyFeelRes.expressionPreset, 'beaming_joy');
    worldStore.anim.dominantEmotion = 'curious';

    // 7. Physical lifting, carrying, throwing, stacking, and dropping real 3D world objects
    const liftBall = synthesizeCarouselYumiReply(
      { userText: 'pick up the ball', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(liftBall.carouselAction?.pickUpObject, 'ball');

    const liftBlock = synthesizeCarouselYumiReply(
      { userText: 'lift the block', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(liftBlock.carouselAction?.pickUpObject, 'block');

    const throwBlock = synthesizeCarouselYumiReply(
      { userText: 'throw the block', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(throwBlock.carouselAction?.throwCarried, true);

    const restackBlocks = synthesizeCarouselYumiReply(
      { userText: 'stack the blocks back up', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(restackBlocks.carouselAction?.restackBlocks, true);

    const carryLantern = synthesizeCarouselYumiReply(
      { userText: 'carry the lantern', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(carryLantern.carouselAction?.pickUpObject, 'lantern');

    carouselStore.pickUpWorldObject('block', 2);
    const holdingRes = synthesizeCarouselYumiReply(
      { userText: 'what are you holding?', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.match(holdingRes.reply, /block/);
    const dropRes = synthesizeCarouselYumiReply(
      { userText: 'put it down', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(dropRes.carouselAction?.dropCarried, true);
    carouselStore.dropOrThrowCarriedObject('drop');

    // Contextual look + carousel follow-up after discussing silence winds the carousel with a natural reply (zero meter dumps!)
    const silenceCarousel = synthesizeCarouselYumiReply(
      {
        userText: "well look behind you, you can play the carousel then it won't be quiet anymore",
        timeOfDay: 'morning',
        weather: 'breeze',
        grudgeScore: 0,
      },
      cortex,
      yumiNet,
    );
    assert.equal(silenceCarousel.carouselAction?.windCarousel, true);
    assert.doesNotMatch(silenceCarousel.reply, /\(\d+\.\dm\)/, 'must never dump raw meter telemetry');
    assert.match(silenceCarousel.reply, /carousel|wind|behind|quiet|silence/i);

    // Direct expression performance & warmth/bond awareness
    const blep = synthesizeCarouselYumiReply(
      { userText: 'blep', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(blep.expressionPreset, 'cheeky_blep');

    const proud = synthesizeCarouselYumiReply(
      { userText: 'good job!', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(proud.expressionPreset, 'proud_puff');

    const starry = synthesizeCarouselYumiReply(
      { userText: 'starry eyes', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(starry.expressionPreset, 'fascinated_sparkle');

    const support = synthesizeCarouselYumiReply(
      { userText: 'i had a rough day', timeOfDay: 'morning', weather: 'breeze', grudgeScore: 0 },
      cortex,
      yumiNet,
    );
    assert.equal(support.expressionPreset, 'touched_teary');
  });
});
