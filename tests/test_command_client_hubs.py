import pytest
from unittest.mock import AsyncMock, call

from pycync import CyncHome, CyncDevice, CyncRoom
from pycync.devices import device_storage
from pycync.devices.device_types import DeviceType
from pycync.tcp.command_client import CommandClient
from pycync.exceptions import CyncError, NoHubConnectedError
from pycync.user import User

# A user of its own: device_storage is module-global, and other test files expect TEST_USER_ID to start empty.
HUBS_USER_ID = 765432
HOME_ID = 4567
PLUG_TYPE = 172  # Wi-Fi plug, can act as a Wi-Fi proxy into the mesh
BULB_TYPE = 17   # Bluetooth-only bulb, cannot


def _device(mesh_id: int, name: str, type_id: int, wifi_connected: bool, home_id: int = HOME_ID) -> CyncDevice:
    return CyncDevice(True, wifi_connected, mesh_id, mesh_id, home_id, name, type_id, DeviceType.LIGHT,
                      f"{mesh_id:012X}", "ID1", "Code")


@pytest.fixture
def devices():
    plug_1 = _device(15, "Plug 1", PLUG_TYPE, True)
    plug_2 = _device(16, "Plug 2", PLUG_TYPE, True)
    plug_offline = _device(17, "Plug 3", PLUG_TYPE, False)
    bulb = _device(7, "Bulb", BULB_TYPE, False)
    home = CyncHome("Home", HOME_ID, [CyncRoom("Room", 1, HOME_ID, [], [plug_1, plug_2, plug_offline, bulb])], [])
    device_storage.set_user_homes(HUBS_USER_ID, [home])
    return plug_1, plug_2, plug_offline, bulb


@pytest.fixture
def client():
    client = CommandClient(User("access", "refresh", "authorize", HUBS_USER_ID, 0))
    client._device_statuses_updated = True
    client._tcp_manager = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_command_is_sent_through_every_connected_hub(client, devices):
    plug_1, plug_2, plug_offline, bulb = devices

    await client.set_power_state(bulb, True)

    hubs = [call.args[0] for call in client._tcp_manager.set_power_state.await_args_list]
    assert hubs == [plug_1, plug_2]
    assert all(call.args[1:] == (bulb.mesh_reference_id, bulb.mesh_group_id, True)
               for call in client._tcp_manager.set_power_state.await_args_list)


@pytest.mark.asyncio
async def test_brightness_is_sent_through_every_connected_hub(client, devices):
    plug_1, plug_2, plug_offline, bulb = devices

    await client.set_brightness(bulb, 40)

    hubs = [call.args[0] for call in client._tcp_manager.set_brightness.await_args_list]
    assert hubs == [plug_1, plug_2]


@pytest.mark.asyncio
async def test_a_failing_hub_does_not_stop_the_others(client, devices):
    plug_1, plug_2, plug_offline, bulb = devices
    # The first hub is unreachable; the command must still go out through the second.
    client._tcp_manager.set_power_state.side_effect = [CyncError("hub 1 unreachable"), None]

    await client.set_power_state(bulb, True)  # no error: another hub accepted it

    hubs = [call.args[0] for call in client._tcp_manager.set_power_state.await_args_list]
    assert hubs == [plug_1, plug_2]


@pytest.mark.asyncio
async def test_error_is_raised_only_when_no_hub_accepts(client, devices):
    plug_1, plug_2, plug_offline, bulb = devices
    client._tcp_manager.set_power_state.side_effect = CyncError("all hubs down")

    with pytest.raises(CyncError):
        await client.set_power_state(bulb, True)

    # Every hub was attempted before the error surfaced.
    hubs = [call.args[0] for call in client._tcp_manager.set_power_state.await_args_list]
    assert hubs == [plug_1, plug_2]


@pytest.fixture
def other_hub(devices):
    other = _device(25, "Other plug", PLUG_TYPE, True, home_id=5678)
    home, = device_storage.get_user_homes(HUBS_USER_ID)
    device_storage.set_user_homes(HUBS_USER_ID, [home, CyncHome("Other", 5678, [], [other])])
    return other


@pytest.mark.asyncio
@pytest.mark.parametrize("method, args", [
    ("set_power_state", (True,)),
    ("set_brightness", (37,)),
    ("set_color_temp", (50,)),
    ("set_rgb", ((10, 20, 30),)),
    ("set_combo", (True, 45, 30, None)),
])
async def test_command_preserves_target_and_stays_in_its_home(client, devices, other_hub, method, args):
    first, second, _, bulb = devices

    await getattr(client, method)(bulb, *args)

    target = (bulb.mesh_reference_id, bulb.mesh_group_id) if method == "set_power_state" else (bulb.mesh_reference_id,)
    assert getattr(client._tcp_manager, method).await_args_list == [
        call(hub, *target, *args) for hub in (first, second)
    ]


@pytest.mark.asyncio
async def test_connected_hub_in_another_home_cannot_route_command(client, devices, other_hub):
    first, second, _, bulb = devices
    first.set_wifi_connected(False)
    second.set_wifi_connected(False)

    with pytest.raises(NoHubConnectedError):
        await client.set_brightness(bulb, 40)
    client._tcp_manager.set_brightness.assert_not_awaited()


@pytest.mark.asyncio
async def test_three_hubs_receive_command_but_only_one_is_polled(client, devices):
    first, second, third, bulb = devices
    third.set_wifi_connected(True)

    await client.update_mesh_devices()
    await client.set_power_state(bulb, True)

    client._tcp_manager.update_mesh_devices.assert_awaited_once_with([first])
    assert client._tcp_manager.set_power_state.await_args_list == [
        call(hub, bulb.mesh_reference_id, bulb.mesh_group_id, True) for hub in (first, second, third)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("successful_hub", [1, 2, 3])
async def test_one_success_is_enough_and_all_three_hubs_are_attempted(client, devices, successful_hub):
    first, second, third, bulb = devices
    third.set_wifi_connected(True)
    send = client._tcp_manager.set_power_state
    send.side_effect = [
        None if index == successful_hub else ConnectionError("write failed")
        for index in (1, 2, 3)
    ]

    await client.set_power_state(bulb, True)

    assert send.await_args_list == [
        call(hub, bulb.mesh_reference_id, bulb.mesh_group_id, True) for hub in (first, second, third)
    ]
