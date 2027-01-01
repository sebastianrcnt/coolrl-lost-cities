import LostCities.FirstClock
import LostCities.AbsoluteExample
import LostCities.TreeNodes
import LostCities.PureBestReply
import LostCities.PureEquilibrium
import LostCities.CountLink
import LostCities.SignalMix
import LostCities.DenialBelief
import LostCities.RiskOptimal
import LostCities.Envelope
import LostCities.SplitRate
import LostCities.Delay
import LostCities.WagerMix
import LostCities.TripleAttain
import LostCities.HandWin
import LostCities.WagerWitness
import LostCities.LastBill
import LostCities.Results
import LostCities.Reachable
import LostCities.ZeroCap
import LostCities.Security
import LostCities.Five
import LostCities.Behavior
import LostCities.Regret
import LostCities.Pile
import LostCities.Guard
import LostCities.ScoreRisk
import LostCities.BudgetExamples
import LostCities.OpenChoice
import LostCities.Sequence
import LostCities.OnPath
import LostCities.Tradeoff
import LostCities.OpenCap
import LostCities.CapValue
import LostCities.Rush
import LostCities.LateOpen

/-! Public entry point and axiom audit of the game-theoretic results. -/
#print axioms LostCities.exists_nash
#print axioms LostCities.equilibrium_value_zero
#print axioms LostCities.cross_equilibrium
#print axioms LostCities.infinite_equilibria
#print axioms LostCities.equilibrium_cardinality
#print axioms LostCities.row_optimal_cardinality
#print axioms LostCities.col_optimal_cardinality
#print axioms LostCities.LastTurn.actual_start
#print axioms LostCities.LastTurn.prefix_play
#print axioms LostCities.LastTurn.different_at_reachable
#print axioms LostCities.profit_exact
#print axioms LostCities.equilibrium_requires_open
#print axioms LostCities.Counts.trace_legal
#print axioms LostCities.Counts.reached
#print axioms LostCities.Counts.losing_open_reachable
#print axioms LostCities.Counts.optimal_last_ply_count
#print axioms LostCities.Counts.all_six
#print axioms LostCities.Counts.opening_risk
#print axioms LostCities.Denial.witness
#print axioms LostCities.Denial.uniform_bound
#print axioms LostCities.Denial.no_always_five
#print axioms LostCities.Denial.no_five_equilibrium

#print axioms LostCities.Finish.same
#print axioms LostCities.Finish.legal_public
#print axioms LostCities.Finish.optimal
#print axioms LostCities.Finish.margin_improves
#print axioms LostCities.Finish.value_bounds
#print axioms LostCities.Finish.regret_bound
#print axioms LostCities.Finish.support_equal
#print axioms LostCities.Finish.terminal_difference
#print axioms LostCities.Finish.best_on_support
#print axioms LostCities.Finish.no_final_open
#print axioms LostCities.Finish.excluded_pair
#print axioms LostCities.Finish.neither_full
#print axioms LostCities.Finish.strict_pair
#print axioms LostCities.Finish.neither_covers
#print axioms LostCities.Finish.positive_covers
#print axioms LostCities.Finish.no_masked_softmax
#print axioms LostCities.Finish.two_lower
#print axioms LostCities.Finish.two_upper
#print axioms LostCities.Finish.two_stock_certificate
#print axioms LostCities.Finish.two_opening_loss
#print axioms LostCities.Finish.Pile.strict_pile
#print axioms LostCities.Finish.idempotent
#print axioms LostCities.Finish.gap_contracts
#print axioms LostCities.Finish.repaired_nash
#print axioms LostCities.Finish.ten
#print axioms LostCities.Finish.open_bound
#print axioms LostCities.Finish.approx_bound


#print axioms LostCities.Denial.miss_one
#print axioms LostCities.Denial.miss_two
#print axioms LostCities.Isolation.restrict
#print axioms LostCities.Selection.threshold_iff
#print axioms LostCities.Selection.budget_iff
#print axioms LostCities.Selection.score_floor
#print axioms LostCities.Selection.coverage_iff
#print axioms LostCities.Collector.force_count
#print axioms LostCities.Collector.earned_bounds
#print axioms LostCities.OpeningTarget.isolate_match
#print axioms LostCities.OpeningTarget.three_ceiling
#print axioms LostCities.OpeningTarget.lowRate_bound
#print axioms LostCities.OpeningTarget.uniform_iff
#print axioms LostCities.OpeningTarget.fixed_iff
#print axioms LostCities.OpeningTarget.floor_iff
#print axioms LostCities.OpeningTarget.fixed_nash_candidates
#print axioms LostCities.OpeningTarget.collector_not_nash
#print axioms LostCities.OpeningTarget.needs_noncollector
#print axioms LostCities.OpeningTarget.pool_ceiling
#print axioms LostCities.OpeningTarget.exact_iff
#print axioms LostCities.OpeningTarget.minimum_iff
#print axioms LostCities.OpeningTarget.rank_guarantee
#print axioms LostCities.OpeningTarget.cost_guarantee
#print axioms LostCities.OpeningTarget.all_rounds_low
#print axioms LostCities.OpeningTarget.floor_exposure
#print axioms LostCities.OpeningTarget.best_own_guarantee
#print axioms LostCities.OpeningTarget.three_wager_exposure
#print axioms LostCities.OpeningTarget.three_column_floor
#print axioms LostCities.Finish.Close.crossed
#print axioms LostCities.Finish.Close.preserves
#print axioms LostCities.Finish.Close.best_two
#print axioms LostCities.Finish.Close.best_one
#print axioms LostCities.Finish.Close.both_counts
#print axioms LostCities.Finish.Comparison.ordered
#print axioms LostCities.Finish.Comparison.nash
#print axioms LostCities.Finish.Cut.equal
#print axioms LostCities.Finish.Cut.best_one
#print axioms LostCities.Finish.Cut.no_gift
#print axioms LostCities.Finish.Filter.no_costly
#print axioms LostCities.Finish.Filter.finances
#print axioms LostCities.Finish.Filter.no_first
#print axioms LostCities.Finish.Guard.at_signal
#print axioms LostCities.Finish.Guard.crossed
#print axioms LostCities.Finish.Guard.preserves
#print axioms LostCities.Finish.Guard.approximate
#print axioms LostCities.Budget.deficit_bounds
#print axioms LostCities.Budget.total_ceiling
#print axioms LostCities.Budget.break_even
#print axioms LostCities.Budget.no_red
#print axioms LostCities.Budget.racing_net_negative
#print axioms LostCities.Budget.five_nine_loss
#print axioms LostCities.Budget.Examples.sharp
#print axioms LostCities.Budget.two_empty_certificate
#print axioms LostCities.Budget.costly_upper
#print axioms LostCities.Budget.pile_cap
#print axioms LostCities.OpenChoice.all_five
#print axioms LostCities.OpenChoice.information_set
#print axioms LostCities.OpenChoice.price
#print axioms LostCities.OpenChoice.must_open
#print axioms LostCities.OpenChoice.saddle
#print axioms LostCities.OpenChoice.visit_total
#print axioms LostCities.OpenChoice.hidden_sum
#print axioms LostCities.OpenChoice.Example.legal_prefix
#print axioms LostCities.OpenChoice.Example.ahead
#print axioms LostCities.OpenChoice.winning_example
#print axioms LostCities.OpenChoice.seven_first
#print axioms LostCities.OpenChoice.stock_cap
#print axioms LostCities.OpenChoice.price_by_rank
#print axioms LostCities.OpenChoice.every_belief

#print axioms LostCities.OpenChoice.equilibrium_finish
#print axioms LostCities.OpenChoice.finish_eight
#print axioms LostCities.OpenChoice.exact_sources
#print axioms LostCities.OpenChoice.start_guarantee
#print axioms LostCities.Sequence.guarantee
#print axioms LostCities.Sequence.three
#print axioms LostCities.Sequence.replies
#print axioms LostCities.ThreeStock.saddle
#print axioms LostCities.ThreeStock.own_mandatory
#print axioms LostCities.ThreeStock.safe_triple
#print axioms LostCities.ThreeStock.margin_saddle
#print axioms LostCities.ThreeStock.mandatory
#print axioms LostCities.FourStock.upper
#print axioms LostCities.FourStock.necessary
#print axioms LostCities.FourStock.optimal_first
#print axioms LostCities.FourStock.exact_gain
#print axioms LostCities.Finish.Recall.remember
#print axioms LostCities.Finish.Recall.on_visit
#print axioms LostCities.Finish.Recall.missed
#print axioms LostCities.Finish.Recall.no_gain
#print axioms LostCities.Finish.Recall.conditional
#print axioms LostCities.OnPath.five_means
#print axioms LostCities.OnPath.three_mean
#print axioms LostCities.OnPath.some_gain
#print axioms LostCities.OnPath.five_or_rival_opens
#print axioms LostCities.FourStock.first_eight
#print axioms LostCities.StockFork.original
#print axioms LostCities.StockFork.reached
#print axioms LostCities.StockFork.indistinguishable
#print axioms LostCities.StockFork.three_value
#print axioms LostCities.StockFork.four_value
#print axioms LostCities.StockFork.conflict
#print axioms LostCities.StockFork.mixed
#print axioms LostCities.StockFork.exact
#print axioms LostCities.Finish.LastBill.charge
#print axioms LostCities.Finish.LastBill.spread
#print axioms LostCities.Finish.LastBill.expected
#print axioms LostCities.Finish.LastBill.bound
#print axioms LostCities.SafeStart.hand_limits
#print axioms LostCities.SafeStart.safe_policy
#print axioms LostCities.SafeStart.sharp_baseline
#print axioms LostCities.SafeStart.safe_frontier
#print axioms LostCities.WagerStock.threshold_table
#print axioms LostCities.WagerStock.necessary
#print axioms LostCities.WagerStock.first
#print axioms LostCities.WagerStock.exact_gain
#print axioms LostCities.WagerStock.Example.reachable_optimum
#print axioms LostCities.Budget.Triple.joint_cap
#print axioms LostCities.Budget.Triple.simultaneous
#print axioms LostCities.Budget.Triple.sharp
#print axioms LostCities.Budget.Triple.five_cap
#print axioms LostCities.Budget.Triple.five_tight
#print axioms LostCities.Budget.Triple.Pair.exact_optimum
#print axioms LostCities.Budget.Triple.Pair.timing
#print axioms LostCities.Budget.Triple.Pair.all_positive
#print axioms LostCities.WagerStock.racing_fourth
#print axioms LostCities.WagerStock.split_eight
#print axioms LostCities.WagerStock.Turn.exact_slot
#print axioms LostCities.WagerStock.Turn.exact_six
#print axioms LostCities.WagerStock.Turn.Mixed.exact
#print axioms LostCities.WagerStock.Turn.Mixed.probability_bound
#print axioms LostCities.Recovery.break_even_iff
#print axioms LostCities.Recovery.denied
#print axioms LostCities.Recovery.unlimited
#print axioms LostCities.Recovery.placement_loss
#print axioms LostCities.Recovery.count_limit
#print axioms LostCities.Recovery.high_opening
#print axioms LostCities.Recovery.Boundary.sharp
#print axioms LostCities.Recovery.top_bound
#print axioms LostCities.Recovery.time_needed
#print axioms LostCities.Recovery.capacity_bound
#print axioms LostCities.Recovery.three_to_five
#print axioms LostCities.Recovery.block_cost
#print axioms LostCities.Recovery.block_limit
#print axioms LostCities.Recovery.block_loss
#print axioms LostCities.Recovery.block_five
#print axioms LostCities.Recovery.patterns
#print axioms LostCities.Recovery.race_blocked
#print axioms LostCities.Recovery.BlockWitness.sharp
#print axioms LostCities.Recovery.time_after_move
#print axioms LostCities.Recovery.action_loss
#print axioms LostCities.Recovery.with_gifts
#print axioms LostCities.Recovery.collective
#print axioms LostCities.Recovery.saved
#print axioms LostCities.Recovery.new_colors
#print axioms LostCities.Recovery.recovery_requires_delay
#print axioms LostCities.OpenRisk.eight_mean
#print axioms LostCities.OpenRisk.exact_eight
#print axioms LostCities.OpenRisk.two_ninths
#print axioms LostCities.OpenRisk.twelve_nineteenths
#print axioms LostCities.OpenRisk.eight_action
#print axioms LostCities.OpenRisk.stock_minimum
#print axioms LostCities.OpenRisk.ply_minimum
#print axioms LostCities.OpenRisk.numbered_action
#print axioms LostCities.OpenRisk.wager_action
#print axioms LostCities.OpenRisk.too_late
#print axioms LostCities.OpenRisk.dead_mean
#print axioms LostCities.OpenRisk.strict_profit_required
#print axioms LostCities.OpenRisk.sharp
#print axioms LostCities.OpenRisk.number_formula
#print axioms LostCities.OpenRisk.wager_formula
#print axioms LostCities.Corner.finite
#print axioms LostCities.Corner.best
#print axioms LostCities.Range.secure
#print axioms LostCities.Range.finite_pairs
#print axioms LostCities.Range.dominates
#print axioms LostCities.Range.attained
#print axioms LostCities.Range.upper_test
#print axioms LostCities.Range.threshold
#print axioms LostCities.Range.intermediate
#print axioms LostCities.Range.endpoints
#print axioms LostCities.Range.opening_interval
#print axioms LostCities.Range.rate_interval
#print axioms LostCities.Range.uniform_gap
#print axioms LostCities.SplitStock.many_deals
#print axioms LostCities.SplitStock.all_rounds
#print axioms LostCities.SplitStock.opening_bound
#print axioms LostCities.SplitStock.epsilon_eq
#print axioms LostCities.SplitStock.tradeoff
#print axioms LostCities.SplitStock.both_bound
#print axioms LostCities.SplitStock.few_supplies
#print axioms LostCities.SplitStock.full_requires_supply
#print axioms LostCities.SplitStock.support_strict
#print axioms LostCities.Finish.TwoBill.at_draw
#print axioms LostCities.Finish.TwoBill.exact_charge
#print axioms LostCities.Finish.TwoBill.expected
#print axioms LostCities.Finish.TwoBill.bound
#print axioms LostCities.Finish.Envelope.attained
#print axioms LostCities.Finish.Envelope.certified
#print axioms LostCities.Finish.Envelope.refinement
#print axioms LostCities.Finish.Envelope.extend
#print axioms LostCities.Finish.Envelope.strict
#print axioms LostCities.Finish.Envelope.sandwich
#print axioms LostCities.Finish.Signal.separated
#print axioms LostCities.Finish.Signal.criterion
#print axioms LostCities.Finish.Signal.uniform
#print axioms LostCities.Finish.Signal.stock_iff
#print axioms LostCities.Finish.Signal.stop_iff
#print axioms LostCities.Finish.Signal.full_iff
#print axioms LostCities.Finish.Signal.Witness.reversal
#print axioms LostCities.Finish.Signal.TwoWitness.reversal
#print axioms LostCities.Finish.Signal.one_iff
#print axioms LostCities.Finish.Signal.two_iff
#print axioms LostCities.Finish.Signal.opening_iff
#print axioms LostCities.Denial.distinct
#print axioms LostCities.Denial.forced
#print axioms LostCities.Denial.Example.actual
#print axioms LostCities.Denial.Example.legal_prefix
#print axioms LostCities.Denial.Mixed.frontier
#print axioms LostCities.Denial.Mixed.support
#print axioms LostCities.Denial.Mixed.reached
#print axioms LostCities.Range.five_bounds
#print axioms LostCities.Range.ninety_nine
#print axioms LostCities.Finish.Signal.classify
#print axioms LostCities.Finish.Signal.close_test
#print axioms LostCities.Finish.Signal.bonus_iff
#print axioms LostCities.Finish.Signal.pile_size
#print axioms LostCities.Finish.Signal.reachable_iff
#print axioms LostCities.Finish.Signal.rank_iff
#print axioms LostCities.Finish.Signal.mixed_other_iff
#print axioms LostCities.Finish.Signal.mixed_stop_iff
#print axioms LostCities.Denial.Hidden.same_view
#print axioms LostCities.Denial.Hidden.hands_pair
#print axioms LostCities.Denial.Hidden.stock_pair
#print axioms LostCities.Denial.Hidden.single_counter
#print axioms LostCities.Denial.Hidden.break_even
#print axioms LostCities.Denial.Hidden.saddle
#print axioms LostCities.Denial.Hidden.forced
#print axioms LostCities.Pure.scaled
#print axioms LostCities.Pure.reverse
#print axioms LostCities.Pure.self
#print axioms LostCities.Pure.safe_iff
#print axioms LostCities.Pure.pair_iff
#print axioms LostCities.Pure.one_plan
#print axioms LostCities.Pure.mirror
#print axioms LostCities.Pure.counter
#print axioms LostCities.Pure.one_sided
#print axioms LostCities.Pure.reduced
#print axioms LostCities.Pure.cover
#print axioms LostCities.Pure.cycle
#print axioms LostCities.Pure.fixed_opponent
#print axioms LostCities.Pure.gap
#print axioms LostCities.Pure.no_self
#print axioms LostCities.Pure.same_margin
#print axioms LostCities.Pure.same_payoff
#print axioms LostCities.Pure.offset
#print axioms LostCities.Pure.compulsory
#print axioms LostCities.Pure.path_if_loss
#print axioms LostCities.Pure.outside
#print axioms LostCities.Pure.ties
#print axioms LostCities.Pure.path_if_nonzero
#print axioms LostCities.Pure.quiet_equilibrium_iff
#print axioms LostCities.Pure.exposed
#print axioms LostCities.Pure.reply_test
#print axioms LostCities.Pure.vertex_pure_iff
#print axioms LostCities.Denial.Hidden.pure_every_prior
#print axioms LostCities.Denial.Hidden.both_at_half
#print axioms LostCities.Tree.first
#print axioms LostCities.Tree.resources_exact
#print axioms LostCities.Tree.cost
#print axioms LostCities.Tree.budget
#print axioms LostCities.Tree.upper
#print axioms LostCities.Tree.twelve
#print axioms LostCities.Tree.initial
#print axioms LostCities.Tree.preserve
#print axioms LostCities.Tree.cap
#print axioms LostCities.Tree.missing
#print axioms LostCities.Tree.exceptional
#print axioms LostCities.Tree.refill
#print axioms LostCities.Tree.flow
#print axioms LostCities.Tree.late
#print axioms LostCities.Tree.early
#print axioms LostCities.Tree.round_bounds
#print axioms LostCities.Tree.pack_count
#print axioms LostCities.Tree.permutations
#print axioms LostCities.Tree.ongoing
#print axioms LostCities.Tree.three
#print axioms LostCities.Tree.standard
#print axioms LostCities.Tree.block
#print axioms LostCities.Tree.canonical_injective
#print axioms LostCities.Tree.per_deal
#print axioms LostCities.Tree.match_digits
#print axioms LostCities.Tree.one_round
#print axioms LostCities.Tree.series_nodes
#print axioms LostCities.Tree.node_ratio
#print axioms LostCities.Tree.node_digits
#print axioms LostCities.OpenCap.Holds.mono
#print axioms LostCities.OpenCap.five_iff
#print axioms LostCities.OpenCap.beaten
#print axioms LostCities.OpenCap.zero_gap
#print axioms LostCities.OpenCap.zero_fails
#print axioms LostCities.Rush.round_exhausts
#print axioms LostCities.Rush.round_short
#print axioms LostCities.OpenCap.holds_iff
#print axioms LostCities.OpenCap.negative_iff
#print axioms LostCities.OpenCap.four_zero_iff
#print axioms LostCities.OpenCap.four_negative_iff
#print axioms LostCities.OpenCap.exists_safe
#print axioms LostCities.OpenCap.four_attack_iff
#print axioms LostCities.Exchange.coupled
#print axioms LostCities.Exchange.exchange
#print axioms LostCities.Exchange.twin
#print axioms LostCities.Exchange.twin_mean
#print axioms LostCities.Exchange.twin_two
#print axioms LostCities.Exchange.twin_three
#print axioms LostCities.Exchange.late_open
#print axioms LostCities.Exchange.late_open_info
