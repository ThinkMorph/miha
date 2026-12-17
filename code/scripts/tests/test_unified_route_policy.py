"""CPU checks for the opt-in, soft Unified route-preference experiment."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.tests.test_tool_only_protocol import production_class, ROOT
from scripts.tests.test_run_adaeval_visual_search_sharded import MODULE as runner
from prompt_protocol import (
    build_unified_system_prompt, UNIFIED_DEFAULT_ROUTE_RULE,
    UNIFIED_VISUAL_EXPLORATION_RULE,
)


class UnifiedRoutePolicyTests(unittest.TestCase):
    def test_default_prompt_bytes_match_pre_intervention_fingerprints(self):
        expected = {
            False: '084d3fb30b3edf50d7f5bc1dcbbf64b2bf82854de6e9103a8c2e824ea4337037',
            True: 'd117509e0e6a640a5c277ecb075e3c25f1c11e31357c52613db011032a6b11ce',
        }
        for generation, digest in expected.items():
            args = self.prompt_args()
            args['enable_image_generation'] = generation
            self.assertEqual(hashlib.sha256(build_unified_system_prompt(**args).encode()).hexdigest(), digest)

    def prompt_args(self):
        return dict(tool_definitions={'Crop': 'definition'}, tool_names=['Crop'],
                    enable_tools=True, enable_image_generation=True,
                    crop_coordinate_mode='relative_0_1')

    def test_intervention_changes_only_preference_rule(self):
        args = self.prompt_args()
        neutral = build_unified_system_prompt(**args)
        biased = build_unified_system_prompt(**args, route_policy='visual_explore_v1')
        self.assertEqual(biased.replace(UNIFIED_VISUAL_EXPLORATION_RULE,
                                       UNIFIED_DEFAULT_ROUTE_RULE), neutral)
        self.assertNotIn('Prefer a direct answer', biased)
        self.assertIn('Direct answering remains allowed', biased)
        self.assertIn('giving particular consideration to generating', biased)
        self.assertEqual(biased.split('Available tool definitions:\n\n')[1],
                         neutral.split('Available tool definitions:\n\n')[1])
        self.assertIn('<image_start>', biased)
        self.assertIn('<answer>...</answer>', biased)
        self.assertIn('</tool_call>', biased)

    def test_bias_cannot_be_enabled_with_missing_capabilities(self):
        for flag in ('enable_tools', 'enable_image_generation'):
            args = self.prompt_args()
            args[flag] = False
            with self.assertRaises(ValueError):
                build_unified_system_prompt(**args, route_policy='visual_explore_v1')

    def test_policy_reaches_actual_model_prompt(self):
        path = ROOT / 'AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py'
        adapter_type = production_class(path, 'ThinkMorphBagel', {'set_tool_system_prompt'})
        model = adapter_type()
        model.tool_prompt_protocol = 'unified'
        model.enable_image_generation = True
        model.crop_coordinate_mode = 'relative_0_1'
        model.route_policy = 'visual_explore_v1'
        model.set_tool_system_prompt({'Crop': 'definition'}, ['Crop'])
        self.assertEqual(model.system_prompt, build_unified_system_prompt(
            **self.prompt_args(), route_policy='visual_explore_v1'))
        cls = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == 'ThinkMorphBagel')
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        self.assertIn('route_policy', [arg.arg for arg in init.args.args])

    def test_runner_preserves_decoding_budgets_and_generation(self):
        args = runner.parse_args(['--mode', 'unified', '--output-root', '/tmp/prompt-test',
                                  '--route-policy', 'visual_explore_v1'])
        cfg = runner.build_shard_config(args, 0, Path('/tmp/prompt-test/shard_0'))
        outer = cfg['model_args']
        inner = outer['model_args']
        self.assertEqual(inner['route_policy'], 'visual_explore_v1')
        self.assertTrue(inner['enable_image_generation'])
        self.assertEqual(outer['max_rounds'], 12)
        self.assertFalse(outer['unlimited_tool_calls'])
        for key, value in {'max_internal_image_rounds': 3, 'image_num_timesteps': 50,
                           'image_timestep_shift': 3.0, 'image_cfg_text_scale': 3.0,
                           'image_cfg_img_scale': 1.5, 'image_seed_base': 42}.items():
            self.assertEqual(inner[key], value)
        with self.assertRaises(SystemExit):
            runner.parse_args(['--mode', 'tool_only', '--output-root', '/tmp/prompt-test',
                               '--route-policy', 'visual_explore_v1'])

    def test_direct_option_shortcut_is_off_and_incompatible_with_exploration(self):
        # The shortcut ends a sample at round 0 on a bare option letter. This
        # model answers with a bare letter first and only then explores, so
        # leaving it on silently suppressed the generation route entirely.
        path = ROOT / 'AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py'
        cls = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == 'ThinkMorphBagel')
        init = next(n for n in cls.body
                    if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        names = [arg.arg for arg in init.args.args]
        self.assertIn('accept_direct_option_answers', names)
        offset = len(names) - len(init.args.defaults)
        default = init.args.defaults[names.index('accept_direct_option_answers') - offset]
        self.assertIs(default.value, False)

        for policy in ('default', 'visual_explore_v1', 'generation_encourage_v1'):
            args = runner.parse_args(['--mode', 'unified', '--output-root', '/tmp/prompt-test',
                                      '--route-policy', policy])
            inner = runner.build_shard_config(args, 0, Path('/tmp/prompt-test/shard_0'))
            self.assertFalse(inner['model_args']['model_args']['accept_direct_option_answers'])

        args = runner.parse_args(['--mode', 'unified', '--output-root', '/tmp/prompt-test',
                                  '--accept-direct-option-answers'])
        inner = runner.build_shard_config(args, 0, Path('/tmp/prompt-test/shard_0'))
        self.assertTrue(inner['model_args']['model_args']['accept_direct_option_answers'])

    def test_generation_encourage_policy_replaces_the_prefer_direct_rule(self):
        # The default rule opens with "Prefer a direct answer", which is the
        # sentence this policy exists to remove: on V* the model reads it plus
        # the benchmark's own "answer directly" instruction and never routes to
        # generation. Only the rule line may differ from the default prompt.
        from prompt_protocol import (
            UNIFIED_ROUTE_POLICIES, build_unified_system_prompt)

        self.assertIn('generation_encourage_v1', UNIFIED_ROUTE_POLICIES)
        kwargs = dict(tool_names=['Point', 'Crop'], enable_tools=True,
                      enable_image_generation=True)
        base = build_unified_system_prompt(**kwargs)
        encouraged = build_unified_system_prompt(
            **kwargs, route_policy='generation_encourage_v1')
        self.assertIn('Prefer a direct answer', base)
        self.assertNotIn('Prefer a direct answer', encouraged)
        self.assertIn('<image_start>', encouraged)
        self.assertNotEqual(base, encouraged)
        # every other numbered protocol line survives untouched
        skip = {'4.'}
        base_lines = [l for l in base.splitlines() if l[:2] not in skip]
        enc_lines = [l for l in encouraged.splitlines() if l[:2] not in skip]
        self.assertEqual(base_lines, enc_lines)

    def test_cannot_mix_neutral_and_biased_trajectories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = runner.parse_args(['--mode', 'unified', '--output-root', directory,
                                      '--route-policy', 'visual_explore_v1'])
            (root / 'shard_0').mkdir()
            (root / 'shard_0/vstar.checkpoint.jsonl').write_text('{}\n')
            manifest = dict(tool_prompt_protocol='unified', crop_coordinate_mode=args.crop_coordinate_mode,
                            tool_parser_sha256=runner.tool_parser_sha256(), route_policy='default')
            (root / 'run_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'route_policy'):
                runner.validate_resume_protocol(args)
            manifest['route_policy'] = 'visual_explore_v1'
            (root / 'run_manifest.json').write_text(json.dumps(manifest))
            runner.validate_resume_protocol(args)


if __name__ == '__main__':
    unittest.main()
