from __future__ import annotations

import torch

from npsa.experiments.mreh_isolation import (
    ArmName,
    construct_registered_arms,
    probe_arm_capacity,
)


def _components(report):
    return {component.component: component for component in report.components}


def test_capacity_and_gradient_accounting_distinguishes_all_five_categories() -> None:
    bundle = construct_registered_arms(101)
    reports = {
        name: probe_arm_capacity(bundle.arm(name)) for name in ArmName
    }
    a = reports[ArmName.FULL]
    b = reports[ArmName.GRAPH_OUTPUT_DISABLED]
    c = reports[ArmName.RELATION_EDGES_DISABLED]

    assert {report.total_stored_parameters for report in reports.values()} == {6374}
    assert a.trainable_parameters == c.trainable_parameters == 6374
    assert b.trainable_parameters == 6230
    assert {report.optimizer_member_parameters for report in reports.values()} == {6374}
    assert {report.forward_exercised_parameters for report in reports.values()} == {6374}
    assert all(report.optimizer_step_calls == 0 for report in reports.values())
    assert all(torch.isfinite(torch.tensor(report.diagnostic_loss)) for report in reports.values())

    a_components = _components(a)
    b_components = _components(b)
    c_components = _components(c)
    assert a_components["mreh_relation_predictors"].nonzero_gradient_elements == 64
    assert b_components["mreh_relation_predictors"].nonzero_gradient_elements == 0
    assert c_components["mreh_relation_predictors"].nonzero_gradient_elements == 0
    assert b_components["relational_output_projection"].trainable_elements == 0
    assert b_components["relational_output_projection"].nonzero_gradient_elements == 0
    assert c_components["mreh_observation_maps"].nonzero_gradient_elements == 36
    assert c_components["relational_cue"].nonzero_gradient_elements == 108
    assert c_components["relational_output_projection"].nonzero_gradient_elements == 144

    assert b.disabled_parameter_names == ("relational_output_projection.weight",)
    assert c.structurally_inactive_parameter_names == (
        "mreh.graph.edge_predictors.0.weight",
        "mreh.graph.edge_predictors.1.weight",
        "mreh.graph.edge_predictors.2.weight",
        "mreh.graph.edge_predictors.3.weight",
    )
    assert a.relation_energy_max_abs > 0
    assert b.relation_energy_max_abs == a.relation_energy_max_abs
    assert c.relation_energy_max_abs == 0.0


def test_c_edge_zero_removes_relation_energy_but_preserves_cue_path() -> None:
    arm = construct_registered_arms(101).arm(ArmName.RELATION_EDGES_DISABLED)
    graph = arm.model.mreh.graph
    generator = torch.Generator().manual_seed(7301)
    states = {
        node.name: torch.randn(
            2,
            node.state_dim,
            dtype=torch.float64,
            generator=generator,
            requires_grad=True,
        )
        for node in graph.nodes
    }
    cues = {
        node.name: torch.randn(
            2, node.cue_dim, dtype=torch.float64, generator=generator
        )
        for node in graph.nodes
        if node.cue_dim is not None
    }
    terms = graph.energy_terms(states, cues)
    assert torch.equal(terms.relation, torch.zeros_like(terms.relation))
    assert bool((terms.cue > 0).all())

    terms.smooth.sum().backward()
    for predictor in graph.edge_predictors:
        assert predictor.weight.grad is None or torch.count_nonzero(predictor.weight.grad) == 0
    assert all(
        observation.weight.grad is not None
        and bool((observation.weight.grad.abs() > 0).any())
        for observation in graph.observation_maps.values()
    )
    assert arm.model.relational_output_projection.weight.requires_grad
    assert torch.count_nonzero(arm.model.relational_output_projection.weight) > 0


def test_graph_computation_is_retained_in_all_arms() -> None:
    bundle = construct_registered_arms(101)
    for name in ArmName:
        report = probe_arm_capacity(bundle.arm(name), torch.arange(8).reshape(1, 8))
        calls = dict(report.called_modules)
        assert calls["mreh.graph.edge_predictors.0"] == 2
        assert calls["mreh.graph.observation_maps.root"] == 2
        assert calls["relational_output_projection"] == 1
