Isaac Teleop web client v1.4.145 (https://nvidia.github.io/IsaacCapture/client/v1.4.145/, gh-pages of
github.com/NVIDIA/IsaacCapture), served by the CloudXR WSS proxy at https://<server>:48322/client/
(isaacteleop CloudXRLauncher host_client=True, TELEOP_WEB_CLIENT_STATIC_DIR=/share/xr_client).

Only change (bundle.js, server-message handler `Ue`): a server message
  {"type": "teleop_state", "message": {"state": "stopped"}}  -> Play enabled again (running=false,
                                                               countdown cleared, same as Reset)
  {"type": "teleop_state", "message": {"state": "running"}}  -> running=true
Sent by gear_sonic/scripts/pico_manager_thread_server.py after an automatic (task success / time
limit) reset. index.html and bundle.emulator.js are unchanged copies.
