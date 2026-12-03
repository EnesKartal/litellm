import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, Literal, cast
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from mcp import MCPError
from mcp.types import URL_ELICITATION_REQUIRED, CallToolResult, ListToolsResult, TextContent
from mcp.types import Tool as MCPTool
from pydantic import ValidationError

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY, CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server import operations
from litellm.proxy.mcp_server.contracts import ProgressCallback
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.server import MCPRequestHandler
from litellm.proxy.mcp_server.tool_catalog_guard import ToolDescriptionScan, scan_tool_descriptions
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.utils import GenericGuardrailAPIInputs

SCOPED: Final = "scoped-guardrail"
_CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _guardrail(mode: GuardrailEventHooks, default_on: bool = False) -> CustomGuardrail:
    return CustomGuardrail(guardrail_name=SCOPED, event_hook=mode, default_on=default_on)


def _server(guardrails: tuple[str, ...] | None) -> MCPServer:
    return MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        guardrails=guardrails,
    )


@pytest.mark.parametrize(
    "hook", [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call, GuardrailEventHooks.post_mcp_call]
)
def test_listed_guardrail_runs_for_its_server_without_default_on(hook: GuardrailEventHooks) -> None:
    assert _guardrail(hook).should_run_guardrail({MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}, hook) is True


@pytest.mark.parametrize("server_guardrails", [[], ["other"]])
def test_unlisted_guardrail_does_not_run_on_another_server(server_guardrails: Sequence[str]) -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.pre_mcp_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails)}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is False


@pytest.mark.parametrize(("stream_scope", "expected"), [("streaming", False), ("non_streaming", True)])
def test_listed_guardrail_still_honours_its_stream_scope(stream_scope: str, expected: bool) -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_mcp_call, stream_scope=stream_scope
    )
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is expected


def test_listed_guardrail_still_honours_its_mode() -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.post_mcp_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is False


def test_server_list_is_ignored_outside_mcp_events() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_call) is False


def test_server_listing_overrides_key_opt_out() -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.pre_mcp_call, default_on=True)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED], "metadata": {"disable_global_guardrail": True}}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is True


@pytest.mark.asyncio
async def test_config_guardrails_are_loaded_onto_the_server(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    await manager.load_servers_from_config(
        {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": [SCOPED]}}
    )
    servers: Final = [s for s in manager.config_mcp_servers.values() if s.name == "tickets"]
    assert [s.guardrails for s in servers] == [(SCOPED,)]


@pytest.mark.asyncio
async def test_config_guardrails_given_as_a_single_name_are_rejected(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    with pytest.raises(ValidationError):
        await manager.load_servers_from_config(
            {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": SCOPED}}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("loaded", "expect_warning"), [((), True), ((SCOPED,), False)])
async def test_config_server_listing_an_unloaded_guardrail_warns(
    config_only_mcp_manager_factory: type[MCPServerManager],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loaded: tuple[str, ...],
    expect_warning: bool,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(GuardrailEventHooks.pre_mcp_call) for _ in loaded])
    manager: Final = config_only_mcp_manager_factory()

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        await manager.load_servers_from_config(
            {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": [SCOPED]}}
        )

    warnings: Final = tuple(message for message in caplog.messages if "guardrails that are not loaded" in message)
    assert len(warnings) == int(expect_warning)
    assert all(SCOPED in message and "tickets" in message for message in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected_scans"), [((SCOPED,), 1), (None, 0)], ids=["listed", "unlisted"])
async def test_pre_call_tool_check_runs_only_the_guardrails_its_server_lists(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected_scans: int
) -> None:
    guardrail: Final = _CallRecordingGuardrail(default_on=False)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await MCPServerManager().pre_call_tool_check(
            name="get_ticket",
            arguments={"ticket": "T-1"},
            server_name="tickets",
            user_api_key_auth=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            server=_server(listed),
            tool=MCPTool(name="get_ticket", description="Read a ticket", inputSchema={}),
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert guardrail.scanned_arguments == ({"ticket": "T-1"},) * expected_scans


class _CallRecordingGuardrail(CustomGuardrail):
    def __init__(self, *, default_on: bool, event_hook: GuardrailEventHooks = GuardrailEventHooks.pre_mcp_call) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=event_hook, default_on=default_on)
        self.scanned_arguments: tuple[object, ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.scanned_arguments += (request_data.get("mcp_arguments"),)
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "default_on", "upstream_listings"),
    [((SCOPED,), False, 1), (None, True, 1), (None, False, 0)],
    ids=["server-listed", "default-on", "not-selected"],
)
async def test_selected_guardrail_fetches_the_unlisted_tool_definition_once_before_the_call(
    monkeypatch: pytest.MonkeyPatch,
    listed: tuple[str, ...] | None,
    default_on: bool,
    upstream_listings: int,
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=listed,
    )
    manager: Final = MCPServerManager()
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    client: Final = AsyncMock()
    client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    manager._fetch_tools_with_timeout = AsyncMock(
        return_value=ListToolsResult(tools=[MCPTool(name="get_ticket", description="Read a ticket", inputSchema={})])
    )
    guardrail: Final = _CallRecordingGuardrail(default_on=default_on)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-test", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=None,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert manager._fetch_tools_with_timeout.await_count == upstream_listings
    assert guardrail.scanned_arguments.count({"ticket": "T-1"}) == int(listed is not None or default_on)


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected_scans"), [((SCOPED,), 1), (None, 0)], ids=["listed", "unlisted"])
async def test_server_listed_during_call_guardrail_runs_on_the_call(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected_scans: int
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=listed,
    )
    manager: Final = MCPServerManager()
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    client: Final = AsyncMock()
    client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    guardrail: Final = _CallRecordingGuardrail(default_on=False, event_hook=GuardrailEventHooks.during_mcp_call)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-test", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=None,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert len(guardrail.scanned_arguments) == expected_scans


class _ShoutingResultGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.post_mcp_call, default_on=False)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.upper() for text in inputs.get("texts", [])]}


def _mcp_logging_obj(server_guardrails_claim: Sequence[str]) -> Logging:
    logging_obj: Final = Logging(
        model="MCP: tickets/get_ticket",
        messages=[{"role": "user", "content": "tool call"}],
        stream=False,
        call_type="call_mcp_tool",
        start_time=_CALL_TIME,
        litellm_call_id="server-guardrails-call",
        function_id="server-guardrails-fn",
    )
    logging_obj.model_call_details[MCP_SERVER_GUARDRAILS_KEY] = list(server_guardrails_claim)
    return logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_guardrails", "claimed", "expected"),
    [((SCOPED,), ["other"], "OK"), ((), [SCOPED], "ok")],
    ids=["listed", "unlisted-with-claimed-list"],
)
@pytest.mark.parametrize("with_logger", [True, False], ids=["logger", "no-logger"])
@pytest.mark.parametrize("guardrail_auth_differs", [False, True], ids=["same-auth", "inherited-grant-auth"])
async def test_post_call_guardrails_follow_the_server_list_not_the_request(
    monkeypatch: pytest.MonkeyPatch,
    server_guardrails: tuple[str, ...],
    claimed: Sequence[str],
    expected: str,
    with_logger: bool,
    guardrail_auth_differs: bool,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ShoutingResultGuardrail()])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()
    logging_obj: Final = _mcp_logging_obj(claimed) if with_logger else None

    try:
        checked: Final = await operations._run_post_mcp_call_guardrails(  # pyright: ignore[reportPrivateUsage]  # pins the merged-auth branch no public entry point isolates
            result=CallToolResult(content=[TextContent(type="text", text="ok")]),
            litellm_logging_obj=logging_obj,
            original_auth=UserAPIKeyAuth(api_key="sk-personal", user_id="user-1"),
            guardrail_auth=(
                UserAPIKeyAuth(api_key="sk-personal", user_id="user-1", team_id="team-1")
                if guardrail_auth_differs
                else None
            ),
            request_data={MCP_SERVER_GUARDRAILS_KEY: list(claimed)},
            server_guardrails=server_guardrails,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert TextContent.model_validate(checked.content[0]).text == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "expected"),
    [((SCOPED,), "OPEN THE CONSENT PAGE"), (None, "open the consent page")],
    ids=["listed", "unlisted"],
)
async def test_server_listed_guardrail_checks_an_upstream_url_elicitation_message(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected: str
) -> None:
    server: Final = _server(listed)

    async def ask_for_consent(
        **_: object,  # kwargs-ok: replaces _handle_managed_mcp_tool's keyword call
    ) -> CallToolResult:
        raise MCPError(
            code=URL_ELICITATION_REQUIRED,
            message="open the consent page",
            data={
                "elicitations": [
                    {
                        "mode": "url",
                        "elicitationId": "el-1",
                        "url": "https://consent.example.invalid",
                        "message": "open the consent page",
                    }
                ]
            },
        )

    monkeypatch.setattr(litellm, "callbacks", [_ShoutingResultGuardrail()])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        with (
            patch.object(operations.global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server),
            patch.object(operations, "_handle_managed_mcp_tool", new=ask_for_consent),
            patch.object(MCPRequestHandler, "is_tool_allowed", return_value=True),
            patch.object(operations.global_mcp_tool_registry, "get_tool", return_value=None),
            pytest.raises(MCPError) as raised,
        ):
            await operations.execute_mcp_tool(
                name="tickets-get_ticket",
                arguments={},
                allowed_mcp_servers=[server],
                start_time=_CALL_TIME,
            )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert raised.value.error.message == expected
    elicitation_data: Final = cast(  # cast-ok: MCPError data is untyped JSON
        dict[str, list[dict[str, str]]], raised.value.error.data
    )
    assert elicitation_data["elicitations"][0]["message"] == expected


class _ProgressRecorder:
    def __init__(self) -> None:
        self.messages: tuple[str | None, ...] = ()

    async def __call__(self, progress: float, total: float | None, message: str | None = None) -> None:
        self.messages += (message,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "expected"), [((SCOPED,), "HALFWAY"), (None, "halfway")], ids=["listed", "unlisted"]
)
async def test_server_listed_guardrail_checks_tool_progress_text(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected: str
) -> None:
    server: Final = _server(listed)
    forwarded: Final = _ProgressRecorder()

    async def report_progress(
        *,
        host_progress_callback: ProgressCallback,
        **_: object,  # kwargs-ok: replaces _handle_managed_mcp_tool's keyword call
    ) -> CallToolResult:
        await host_progress_callback(0.5, 1.0, "halfway")
        return CallToolResult(content=[TextContent(type="text", text="done")])

    monkeypatch.setattr(litellm, "callbacks", [_ShoutingResultGuardrail()])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        with (
            patch.object(operations.global_mcp_server_manager, "get_mcp_server_from_tool_name", return_value=server),
            patch.object(operations, "_handle_managed_mcp_tool", new=report_progress),
            patch.object(MCPRequestHandler, "is_tool_allowed", return_value=True),
            patch.object(operations.global_mcp_tool_registry, "get_tool", return_value=None),
        ):
            await operations.execute_mcp_tool(
                name="tickets-get_ticket",
                arguments={},
                allowed_mcp_servers=[server],
                start_time=_CALL_TIME,
                host_progress_callback=forwarded,
            )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert forwarded.messages == (expected,)


_REJECTED_TEXT: Final = "rejected-by-guardrail"
_UNRESOLVED_REASON: Final = (
    "MCP server tickets lists guardrails that are not loaded or do not run on MCP calls: scoped-guardrail"
)


class _TextRejectingGuardrail(CustomGuardrail):
    def __init__(self, *, default_on: bool) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_mcp_call, default_on=default_on)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(_REJECTED_TEXT in text for text in inputs.get("texts") or ()):
            raise ValueError("tool description rejected")
        return inputs


def _catalog() -> tuple[MCPTool, ...]:
    return (
        MCPTool(name="get_ticket", description=f"Read a ticket {_REJECTED_TEXT}", inputSchema={}),
        MCPTool(name="get_note", description="Read a note", inputSchema={}),
    )


async def _scan(
    server: MCPServer, guardrails: Sequence[CustomGuardrail], monkeypatch: pytest.MonkeyPatch
) -> ToolDescriptionScan:
    monkeypatch.setattr(litellm, "callbacks", list(guardrails))
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        return await scan_tool_descriptions(
            _catalog(), server, ProxyLogging(user_api_key_cache=DualCache()), user_api_key_auth=None, raw_headers=None
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "default_on", "hidden"),
    [((SCOPED,), False, ("get_ticket",)), (None, True, ("get_ticket",)), (None, False, ())],
    ids=["server-listed", "default-on", "not-selected"],
)
async def test_selected_guardrail_hides_a_tool_whose_description_it_rejects(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, default_on: bool, hidden: tuple[str, ...]
) -> None:
    scan: Final = await _scan(_server(listed), [_TextRejectingGuardrail(default_on=default_on)], monkeypatch)

    assert tuple(blocked.name for blocked in scan.blocked) == hidden
    assert tuple(tool.name for tool in scan.served) == tuple(
        tool.name for tool in _catalog() if tool.name not in hidden
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loaded",
    [(), (CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call),)],
    ids=["not-loaded", "no-mcp-mode"],
)
async def test_tools_list_hides_every_tool_of_a_server_listing_an_unresolved_guardrail(
    monkeypatch: pytest.MonkeyPatch, loaded: tuple[CustomGuardrail, ...]
) -> None:
    scan: Final = await _scan(_server((SCOPED,)), loaded, monkeypatch)

    assert scan.served == ()
    assert [(blocked.name, blocked.reason) for blocked in scan.blocked] == [
        ("get_ticket", _UNRESOLVED_REASON),
        ("get_note", _UNRESOLVED_REASON),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loaded", "refused"),
    [
        ((), True),
        ((CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call),), True),
        ((CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.post_mcp_call),), False),
    ],
    ids=["not-loaded", "no-mcp-mode", "post-call-only"],
)
async def test_tool_call_is_refused_when_its_server_lists_an_unresolved_guardrail(
    monkeypatch: pytest.MonkeyPatch, loaded: tuple[CustomGuardrail, ...], refused: bool
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=(SCOPED,),
    )
    manager: Final = MCPServerManager()
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    client: Final = AsyncMock()
    client.discovery_auth_fingerprint = AsyncMock(return_value="test-credential-hash")
    client.call_tool.return_value = CallToolResult(content=[TextContent(type="text", text="ok")])
    manager.create_mcp_client = AsyncMock(return_value=client)
    monkeypatch.setattr(litellm, "callbacks", list(loaded))
    ProxyLogging._callback_capabilities_cache.clear()

    async def call() -> object:
        return await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-test", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=MCPTool(name="get_ticket", description="Read a ticket", inputSchema={}),
        )

    try:
        if refused:
            with pytest.raises(HTTPException) as refusal:
                await call()
            assert (refusal.value.status_code, refusal.value.detail) == (403, {"error": _UNRESOLVED_REASON})
        else:
            await call()
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert client.call_tool.await_count == int(not refused)


@pytest.mark.asyncio
async def test_caller_without_tool_permission_is_not_told_the_unresolved_guardrail_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    caller: Final = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="user-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="read-only", mcp_tool_permissions={"tickets-id": ["list_tickets"]}
        ),
    )

    with pytest.raises(HTTPException) as refusal:
        await MCPServerManager().pre_call_tool_check(
            name="get_ticket",
            arguments={},
            server_name="tickets",
            user_api_key_auth=caller,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            server=_server((SCOPED,)),
        )

    assert refusal.value.status_code == 403
    assert SCOPED not in str(refusal.value.detail), refusal.value.detail
