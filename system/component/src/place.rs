// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Places and component lifecycle (architecture §4.3).
//!
//! A **place** is a slot identified by its manifest's hash and an endpoint
//! capability; an instance occupies it; clients hold the endpoint, which
//! survives every occupant (F A25). Restart is a new spawn with a new handle
//! table and a higher epoch; the restart policy — never, on fault, always, a
//! maximum inside a budget window read from `Env` — is declared in the
//! manifest; exhaustion retires the place.
//!
//! This module is the SDK-side half of that contract: it models the place, the
//! durable endpoint ticket a client holds, and the occupant's lifecycle calls
//! (`publish_endpoint`, `declare_quiescence`, `retire`). Starting and stopping
//! real components is `soliton-boot`'s job, not this crate's — a place here
//! survives its occupant; restart is a new spawn, never a resurrection.

use sol_abi::{
    ADMISSION_BUDGET_REFUSED, ARGUMENT_INVALID_FIELD, AUTHORITY_MISSING_CAPABILITY,
    CompiledManifest, ObjType, PEER_CLOSED, PEER_RESTARTED, RestartPolicy, Rights, SolError,
};
use sol_runtime::{AnyHandle, Backend, Channel, Env, Event, Handle, RawHandle};

use crate::state::StateTree;

/// The first live epoch. Epoch `0` marks a place that has never been occupied,
/// mirroring generation `0` being unmintable in the handle ABI.
pub const FIRST_EPOCH: u32 = 1;

/// Rights a connecting client gets on the occupant's published endpoint: send
/// and receive, never re-share (`DUPLICATE` stays with the place's master).
const CLIENT_ENDPOINT_RIGHTS: Rights = Rights::CHANNEL_SEND.merge(Rights::CHANNEL_RECEIVE);

/// One millisecond in Env nanoseconds on the default 1 ns/tick scale
/// (`DeterministicEnv`). The restart ledger and the backoff advance `Env` by
/// this many ticks per millisecond; environments with a different `ns_per_tick`
/// scale their ticks to match.
const NS_PER_MS: u64 = 1_000_000;

/// The durable endpoint capability a client holds for a place.
///
/// The ticket carries the place's identity and the epoch the client last
/// observed — deliberately *not* the occupant's channel handle, which is
/// per-connection. The ticket survives every occupant restart; a stale epoch
/// surfaces as `PEER_RESTARTED` with the new occupant's epoch in `detail`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Endpoint {
    place: [u8; 32],
    observed_epoch: Option<u32>,
}

impl Endpoint {
    /// Mint a client ticket for `place`; the client has never connected yet.
    #[must_use]
    pub const fn new(place: [u8; 32]) -> Self {
        Self {
            place,
            observed_epoch: None,
        }
    }

    /// The place this ticket names (the occupant manifest's identity hash).
    #[must_use]
    pub const fn place(&self) -> &[u8; 32] {
        &self.place
    }

    /// Mint a ticket that last observed `epoch` on `place` — a client
    /// reconnecting from a cached directory entry, or a caller replaying the
    /// epoch it read out of the last `PEER_RESTARTED` detail.
    #[must_use]
    pub const fn with_observed_epoch(place: [u8; 32], epoch: u32) -> Self {
        Self {
            place,
            observed_epoch: Some(epoch),
        }
    }

    /// The epoch this ticket last observed (`None` = never connected).
    #[must_use]
    pub const fn observed_epoch(&self) -> Option<u32> {
        self.observed_epoch
    }
}

/// The lifecycle phase of a place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlaceState {
    /// No occupant (never spawned, or the occupant left). Connects pend: the
    /// caller's deadline policy decides between waiting and giving up.
    Empty,
    /// An instance occupies the place.
    Occupied,
    /// Retired permanently — restart budget exhausted. The endpoint is closed
    /// and connects refuse with `PEER_CLOSED`.
    Retired,
}

/// A place: a slot identified by its manifest hash and an endpoint capability.
///
/// The place outlives every occupant. Occupants come and go through
/// [`Component::bootstrap`] and [`Component::retire`]; the restart ledger and
/// the budget live here, driven only by `Env` (invariant I6).
#[derive(Clone, Debug)]
pub struct Place {
    manifest_hash: [u8; 32],
    epoch: u32,
    state: PlaceState,
    /// The master client end of the current occupant's published channel;
    /// duplicated per connect. `None` when nobody has published.
    endpoint_master: Option<RawHandle>,
    restart_policy: RestartPolicy,
    max_restarts: u32,
    budget_window_ms: u32,
    backoff_ms: u32,
    /// Restart timestamps in Env ns inside the budget window, oldest first.
    restart_ns: Vec<u64>,
}

impl Place {
    /// Open a place for the component identified by `manifest_hash`, reading
    /// the declared restart policy, budget and backoff off the compiled
    /// manifest.
    #[must_use]
    pub fn new(manifest_hash: [u8; 32], manifest: &CompiledManifest<'_>) -> Self {
        let header = manifest.header();
        Self {
            manifest_hash,
            epoch: 0,
            state: PlaceState::Empty,
            endpoint_master: None,
            restart_policy: manifest.restart_policy(),
            max_restarts: header.max_restarts,
            budget_window_ms: header.budget_window_ms,
            backoff_ms: header.backoff_ms,
            restart_ns: Vec::new(),
        }
    }

    /// The place's identity (the occupant manifest's identity hash).
    #[must_use]
    pub const fn manifest_hash(&self) -> &[u8; 32] {
        &self.manifest_hash
    }

    /// The current occupant epoch (`0` = never occupied).
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The current lifecycle phase.
    #[must_use]
    pub const fn state(&self) -> PlaceState {
        self.state
    }

    /// The declared restart policy.
    #[must_use]
    pub const fn restart_policy(&self) -> RestartPolicy {
        self.restart_policy
    }

    /// `true` when the place is retired permanently.
    #[must_use]
    pub const fn is_retired(&self) -> bool {
        matches!(self.state, PlaceState::Retired)
    }

    /// The durable endpoint capability, as a client ticket observing the
    /// current epoch (`None` on a never-occupied place).
    #[must_use]
    pub fn endpoint(&self) -> Endpoint {
        Endpoint {
            place: self.manifest_hash,
            observed_epoch: if self.epoch == 0 {
                None
            } else {
                Some(self.epoch)
            },
        }
    }

    /// Restart ledger bookkeeping: prune the window, enforce the budget,
    /// advance the backoff.
    ///
    /// Called by [`Component::bootstrap`] before a restart spawn. Budget
    /// exhaustion retires the place — restart is a new spawn, never a
    /// resurrection. A `budget_window_ms` of `0` declares no window: the
    /// `max_restarts` ceiling only binds inside a declared window.
    ///
    /// # Errors
    ///
    /// `ADMISSION_BUDGET_REFUSED` (`detail = max_restarts`) when the declared
    /// restart budget inside the window is exhausted; the place is retired on
    /// that refusal.
    pub fn check_restart(&mut self, env: &mut dyn Env) -> Result<(), SolError> {
        let now_ns = env.now_ns();
        let window_ns = u64::from(self.budget_window_ms).saturating_mul(NS_PER_MS);
        self.restart_ns
            .retain(|&ts| ts > now_ns.saturating_sub(window_ns));
        if self.restart_ns.len() >= self.max_restarts as usize {
            // Budget exhausted: the place dies here. The master endpoint was
            // already closed when the previous occupant left; a retired place
            // holds nothing.
            self.state = PlaceState::Retired;
            return Err(ADMISSION_BUDGET_REFUSED.with_detail(self.max_restarts));
        }
        // Backoff advances the injected clock before the new spawn: the
        // restart's ledger entry lands behind the declared backoff, so a
        // burst of faults is spread exactly as declared.
        let backoff_ticks = u64::from(self.backoff_ms).saturating_mul(NS_PER_MS);
        env.advance(backoff_ticks);
        self.restart_ns.push(env.now_ns());
        Ok(())
    }

    /// Connect a client through this place's endpoint to the current occupant.
    ///
    /// Outcomes, per architecture §4.3: a channel when an occupant is live,
    /// published, and the ticket's epoch matches; `Ok(None)` when the place is
    /// empty or unpublished (the pend-vs-timeout policy is the caller's — the
    /// deadline lives with the connecter); `PEER_RESTARTED` when the ticket's
    /// epoch is stale — the ticket is refreshed to the new occupant's epoch so
    /// a retry can proceed; `PEER_CLOSED` when the place is retired.
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` for a ticket naming a different place,
    /// `PEER_RESTARTED` for a stale epoch, `PEER_CLOSED` for a retired place.
    pub fn connect(
        &self,
        backend: &(impl Backend + ?Sized),
        ticket: &mut Endpoint,
    ) -> Result<Option<Handle<Channel>>, SolError> {
        if ticket.place != self.manifest_hash {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        if self.is_retired() {
            return Err(PEER_CLOSED.with_detail(self.epoch));
        }
        let Some(master) = self.endpoint_master else {
            // Empty place (or an occupant that has not published yet): pend.
            return Ok(None);
        };
        if ticket
            .observed_epoch
            .is_some_and(|observed| observed != self.epoch)
        {
            // The occupant restarted under a newer epoch than the caller's
            // handle expects. Refresh the ticket with the new epoch — the
            // error still reports what the caller's handle was missing.
            ticket.observed_epoch = Some(self.epoch);
            return Err(PEER_RESTARTED.with_detail(self.epoch));
        }
        let raw = backend.handle_duplicate(master, CLIENT_ENDPOINT_RIGHTS)?;
        ticket.observed_epoch = Some(self.epoch);
        Ok(Some(Handle::<Channel>::new(raw, CLIENT_ENDPOINT_RIGHTS)?))
    }

    /// Retire the place permanently: close the endpoint master, refuse all
    /// future connects with `PEER_CLOSED`.
    ///
    /// Called on restart-budget exhaustion; the boot supervisor may also call
    /// it for an administratively dead place.
    pub fn retire(&mut self, backend: &(impl Backend + ?Sized)) {
        if let Some(master) = self.endpoint_master.take() {
            let _ = backend.handle_close(master);
        }
        self.state = PlaceState::Retired;
    }
}

/// The bootstrap handle table a new spawn is handed (see [`crate::bootstrap`]).
///
/// Not `Clone`: the handles are move-only capabilities, and duplicating a
/// table outside the backend is exactly the ambient authority the ABI forbids.
#[derive(PartialEq, Eq, Debug)]
pub struct Handles {
    control: Handle<Channel>,
    event: Handle<Event>,
    grants: Vec<AnyHandle>,
}

impl Handles {
    /// The occupant's end of its control channel. The supervisor's half is
    /// minted by the supervisor; a bootstrap without one closes its half, so
    /// control traffic fails closed (`PEER_CLOSED`) instead of succeeding
    /// into nothing.
    #[must_use]
    pub const fn control(&self) -> &Handle<Channel> {
        &self.control
    }

    /// The occupant's self-signalling event.
    #[must_use]
    pub const fn event(&self) -> &Handle<Event> {
        &self.event
    }

    /// The granted capabilities, one per manifest `needs` ordinal, in order.
    #[must_use]
    pub fn grants(&self) -> &[AnyHandle] {
        &self.grants
    }
}

/// An instance occupying a place: the new spawn the bootstrap protocol hands
/// its manifest and handle table.
///
/// Deliberately not `Clone`: a component is one occupant. Restart is a new
/// spawn from a new bootstrap, never a resurrection of this value.
#[derive(Debug)]
pub struct Component<'m> {
    manifest: CompiledManifest<'m>,
    handles: Handles,
    epoch: u32,
    quiescent: bool,
    /// Per-`provides`-ordinal server end of the published channel.
    published: Vec<Option<RawHandle>>,
    /// The published state tree (after `publish_state`).
    state: Option<StateTree>,
    /// Set once this occupant has retired; a retired component is a husk
    /// whose handles are closed, and every further lifecycle call refuses.
    retired: bool,
}

impl<'m> Component<'m> {
    /// Take occupancy: publish this spawn on `place` at a fresh epoch, and
    /// build the bootstrap handle table. The handle-table contract (control
    /// channel, self-signalling event, one grant per declared need, granted by
    /// the caller in `needs` order) is [`crate::bootstrap`]'s.
    ///
    /// # Errors
    ///
    /// `PEER_CLOSED` for a retired place, `ARGUMENT_INVALID_FIELD` when the
    /// place is still occupied or `grants` names more capabilities than the
    /// manifest declares, `AUTHORITY_MISSING_CAPABILITY` when a declared need
    /// has no grant, `ADMISSION_BUDGET_REFUSED` when a restart exhausts the
    /// declared budget (which also retires the place).
    pub fn bootstrap(
        place: &mut Place,
        backend: &(impl Backend + ?Sized),
        manifest: CompiledManifest<'m>,
        env: &mut dyn Env,
        grants: Vec<AnyHandle>,
    ) -> Result<Self, SolError> {
        match place.state {
            PlaceState::Retired => return Err(PEER_CLOSED.with_detail(place.epoch)),
            PlaceState::Occupied => {
                // The supervisor retires (or drops) a dead occupant before
                // spawning its replacement; occupancy is exclusive.
                return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
            }
            PlaceState::Empty => {}
        }
        // No ambient authority: exactly what the manifest declares, granted by
        // the caller, in `needs` order. Validated before the place is touched
        // or any handle is minted, so a refused bootstrap leaves the place and
        // the backend table untouched; the grants move into the occupant —
        // they are capabilities, not data.
        let needs = manifest.needs().len();
        if grants.len() > needs {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(needs as u32));
        }
        if grants.len() < needs {
            return Err(AUTHORITY_MISSING_CAPABILITY.with_detail(grants.len() as u32));
        }

        let is_restart = place.epoch >= FIRST_EPOCH;
        if is_restart {
            // Budget refusal retires the place and propagates the error.
            place.check_restart(env)?;
            // A stale master from an uncleanly-reaped occupant must not leak
            // into the new spawn's endpoint.
            if let Some(master) = place.endpoint_master.take() {
                let _ = backend.handle_close(master);
            }
        }
        // The fallible backend calls run BEFORE the occupancy mutation: a
        // quota refusal or any other failure here must leave the place
        // Empty at its pre-epoch value (the contract above and the AGENTS.md
        // occupancy model — a transient failure must not wedge the place).
        let (supervisor_end, occupant_end) = backend.channel_create()?;
        let _ = backend.handle_close(supervisor_end);
        let control = Handle::<Channel>::new(occupant_end, ObjType::CHANNEL.vocabulary())?;
        // The channel is already allocated: if the event refuses (quota),
        // close the occupant end on the way out or the slot leaks and the
        // table wedges for the re-spawn this contract promises.
        let event_raw = backend.event_create().inspect_err(|_e| {
            // The channel is already allocated: if the event refuses
            // (quota), close the occupant end on the way out or the
            // slot leaks and the table wedges for the re-spawn this
            // contract promises.
            let _ = backend.handle_close(occupant_end);
        })?;
        let event = Handle::<Event>::new(event_raw, ObjType::EVENT.default_rights())?;

        // The epoch bump is the place's own word, written by whoever holds
        // `&mut Place` — there is no lock and no shared-memory epoch here.
        // Every fallible call above has succeeded: the place commits.
        place.epoch = place.epoch.saturating_add(1);
        place.state = PlaceState::Occupied;

        Ok(Self {
            handles: Handles {
                control,
                event,
                grants,
            },
            manifest,
            epoch: place.epoch,
            quiescent: false,
            published: vec![None; manifest.provides().len()],
            state: None,
            retired: false,
        })
    }

    /// The compiled manifest this spawn was admitted under.
    #[must_use]
    pub const fn manifest(&self) -> &CompiledManifest<'m> {
        &self.manifest
    }

    /// The epoch this spawn occupies the place under.
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The bootstrap handle table.
    #[must_use]
    pub const fn handles(&self) -> &Handles {
        &self.handles
    }

    /// `true` once the occupant has declared quiescence.
    #[must_use]
    pub const fn is_quiescent(&self) -> bool {
        self.quiescent
    }

    /// The published state tree, if the occupant published one.
    #[must_use]
    pub const fn state(&self) -> Option<&StateTree> {
        self.state.as_ref()
    }

    /// Publish the endpoint declared at `provides` ordinal on the place: mint
    /// the occupant's channel, hand the master client end to the place, and
    /// return the durable ticket clients may hold (observing this spawn's
    /// epoch).
    ///
    /// # Errors
    ///
    /// `PEER_CLOSED` after quiescence, `ARGUMENT_INVALID_FIELD` for an
    /// out-of-range or already-published ordinal (detail = the ordinal as
    /// written).
    pub fn publish_endpoint(
        &mut self,
        place: &mut Place,
        backend: &(impl Backend + ?Sized),
        ordinal: usize,
    ) -> Result<Endpoint, SolError> {
        if self.quiescent {
            return Err(PEER_CLOSED.with_detail(self.epoch));
        }
        if ordinal >= self.published.len() || self.published[ordinal].is_some() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(ordinal as u32));
        }
        let (client, server) = backend.channel_create()?;
        self.published[ordinal] = Some(server);
        // The place's master speaks the full channel vocabulary so connects
        // can hand out narrowed duplicates; the occupant serves its own end.
        if let Some(stale) = place.endpoint_master.replace(client) {
            let _ = backend.handle_close(stale);
        }
        Ok(place.endpoint())
    }

    /// Publish the typed state tree whose schema was written before the first
    /// instruction (F A27).
    ///
    /// # Errors
    ///
    /// `PEER_CLOSED` after quiescence; `ARGUMENT_INVALID_FIELD` when the tree
    /// is not built over the manifest's declared `state_schema`.
    pub fn publish_state(&mut self, tree: StateTree) -> Result<(), SolError> {
        if self.quiescent {
            return Err(PEER_CLOSED.with_detail(self.epoch));
        }
        if tree.id() != self.manifest.state_schema() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        self.state = Some(tree);
        Ok(())
    }

    /// Declare quiescence: no more work in flight, the occupant may be retired
    /// (or the place may pend for a successor). Idempotent.
    ///
    /// After this, publishes are refused with `PEER_CLOSED` — the occupant has
    /// told every client it is done.
    pub fn declare_quiescence(&mut self) -> Result<(), SolError> {
        self.quiescent = true;
        Ok(())
    }

    /// Retire this occupant from the place. Requires declared quiescence:
    /// retiring an occupant with work in flight would drop it, so it is a
    /// protocol-order violation, refused with `ARGUMENT_INVALID_FIELD`.
    ///
    /// The place survives — state back to `Empty`, endpoint master closed, and
    /// a future spawn (a restart) continues under a higher epoch. Exhausting
    /// the restart budget is what retires the *place*. This occupant becomes a
    /// husk: its handles are closed, and every later lifecycle call refuses
    /// (`PEER_CLOSED` for a second retire).
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` when the occupant has not declared quiescence;
    /// `PEER_CLOSED` when this occupant already retired.
    pub fn retire(
        &mut self,
        place: &mut Place,
        backend: &(impl Backend + ?Sized),
    ) -> Result<(), SolError> {
        if !self.quiescent {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        if self.retired {
            return Err(PEER_CLOSED.with_detail(self.epoch));
        }
        for server in self.published.iter().flatten() {
            let _ = backend.handle_close(*server);
        }
        self.published = vec![None; self.published.len()];
        // `Handle::close` consumes the wrapper; behind `&mut self` the close
        // goes through the backend with the raw value instead.
        let _ = backend.handle_close(self.handles.control.raw());
        let _ = backend.handle_close(self.handles.event.raw());
        if let Some(master) = place.endpoint_master.take() {
            let _ = backend.handle_close(master);
        }
        self.retired = true;
        place.state = PlaceState::Empty;
        Ok(())
    }

    /// The endpoint name declared at `provides` ordinal, for diagnostics.
    #[must_use]
    pub fn endpoint_name(&self, ordinal: usize) -> Option<&'m str> {
        self.manifest.provides().get(ordinal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::ManifestBuf;
    use sol_abi::{IsolationProfile, MANIFEST_MAGIC, MANIFEST_VERSION, RESOURCE_QUOTA_EXHAUSTED};
    use sol_runtime::{DeterministicEnv, HostBackend};

    /// Encode a minimal valid record for the component under test (fixture;
    /// the real compiler runs in `tests/`).
    fn encode(name: &str, program: &str, provides: &[&str], needs: &[&str]) -> Vec<u8> {
        fn put(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn table(out: &mut Vec<u8>, items: &[&str]) {
            out.extend_from_slice(&(items.len() as u16).to_le_bytes());
            for item in items {
                put(out, item);
            }
        }
        let mut payload = Vec::new();
        put(&mut payload, name);
        put(&mut payload, program);
        table(&mut payload, provides);
        table(&mut payload, needs);
        table(&mut payload, &[]);
        put(&mut payload, "soliton.test.v1");

        let mut header = sol_abi::CompiledManifestHeader {
            magic: MANIFEST_MAGIC,
            version: MANIFEST_VERSION,
            isolation: IsolationProfile::Isolated.as_u8(),
            restart_policy: RestartPolicy::OnFault.as_u8(),
            max_restarts: 2,
            budget_window_ms: 60_000,
            backoff_ms: 100,
            _pad: [0; 4],
            memory_bytes: 1_048_576,
            threads: 1,
            payload_len: payload.len() as u32,
            identity_hash: [0; 32],
        };
        header.identity_hash = sol_abi::manifest_identity_hash(&header, &payload);
        let mut out = Vec::with_capacity(sol_abi::HEADER_SIZE + payload.len());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn make_grant(backend: &HostBackend) -> AnyHandle {
        let raw = backend.event_create().expect("event");
        AnyHandle::new(raw, ObjType::EVENT, ObjType::EVENT.default_rights()).expect("valid grant")
    }

    /// Spawn, quiesce, retire — one clean occupancy round.
    fn occupy_retire_clean(
        place: &mut Place,
        backend: &HostBackend,
        manifest: CompiledManifest<'_>,
        env: &mut dyn Env,
        grants: Vec<AnyHandle>,
    ) {
        let mut c = Component::bootstrap(place, backend, manifest, env, grants).expect("spawn");
        c.declare_quiescence().expect("quiesce");
        c.retire(place, backend).expect("retire");
    }

    #[test]
    fn bootstrap_mints_handle_table_and_refuses_wrong_grant_counts() {
        let buf = ManifestBuf::from_bytes(encode(
            "svc",
            "soliton-svc",
            &["svc.ep"],
            &["cap.a", "cap.b"],
        ))
        .expect("valid");
        let manifest = buf.decode();
        let backend = HostBackend::new();
        let mut env = DeterministicEnv::new(7, "test");
        let mut place = Place::new(buf.identity(), &manifest);

        // Fewer grants than needs: the first unsatisfied need ordinal.
        let one_grant = vec![make_grant(&backend)];
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, one_grant)
            .expect_err("needs is 2, grants is 1");
        assert_eq!(err, AUTHORITY_MISSING_CAPABILITY.with_detail(1));

        // More grants than needs: the first out-of-range grant ordinal.
        let grants = vec![
            make_grant(&backend),
            make_grant(&backend),
            make_grant(&backend),
        ];
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, grants)
            .expect_err("3 grants for 2 needs");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(2));

        // Exactly the declared needs bootstrap cleanly.
        let grants = vec![make_grant(&backend), make_grant(&backend)];
        let component = Component::bootstrap(&mut place, &backend, manifest, &mut env, grants)
            .expect("declared needs satisfied");
        assert_eq!(place.epoch(), FIRST_EPOCH);
        assert_eq!(component.epoch(), FIRST_EPOCH);
        assert_eq!(place.state(), PlaceState::Occupied);
        assert_eq!(component.handles().grants().len(), 2);
        assert_eq!(component.handles().control().obj_type(), ObjType::CHANNEL);
        assert_eq!(component.handles().event().obj_type(), ObjType::EVENT);

        // Bootstrap is exclusive: a second spawn on the occupied place refuses.
        let grants = vec![make_grant(&backend), make_grant(&backend)];
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, grants)
            .expect_err("place already occupied");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(0));
    }

    /// A bootstrap whose backend calls fail mid-way (quota-gated
    /// channel_create) must leave the place Empty at its PRE-EPOCH value —
    /// the occupancy mutation happens only after every fallible call
    /// succeeds. A wedged Occupied place with no occupant would be
    /// permanent loss from a transient quota condition (the one-way
    /// recovery was Place::retire).
    #[test]
    fn quota_refused_bootstrap_leaves_the_place_empty_and_spawnable() {
        let buf = ManifestBuf::from_bytes(encode(
            "svc",
            "soliton-svc",
            &["svc.ep"],
            &["cap.a", "cap.b"],
        ))
        .expect("valid");
        let manifest = buf.decode();
        // 3-slot table: two grants leave only one free slot, and the
        // bootstrap's channel_create needs TWO free slots (its + the
        // event's) — it refuses mid-bootstrap.
        let backend = HostBackend::with_limits(3, 8, 8, 8).expect("limits");
        let mut env = DeterministicEnv::new(11, "quota-test");
        let mut place = Place::new(buf.identity(), &manifest);

        let grants = vec![make_grant(&backend), make_grant(&backend)];
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, grants)
            .expect_err("the table cannot fit 2 grants + channel + event");
        assert_eq!(err, RESOURCE_QUOTA_EXHAUSTED.with_detail(3));

        // The contract: the place is Empty at its PRE-EPOCH value — not
        // Occupied with no occupant, which only retire could undo.
        assert_eq!(place.state(), PlaceState::Empty);
        assert_eq!(place.epoch(), 0);

        // The place must be spawnable again — on a fresh backend table
        // (the saturated 3-slot table cannot fit another needs=2 spawn;
        // the contract under test is the PLACE's survival, not the table's).
        let fresh = HostBackend::new();
        let grants = vec![make_grant(&fresh), make_grant(&fresh)];
        let _ = Component::bootstrap(&mut place, &fresh, manifest, &mut env, grants)
            .expect("the place survives a failed bootstrap");
        assert_eq!(place.state(), PlaceState::Occupied);
    }

    #[test]
    fn connect_pends_then_survives_restart_with_peer_restarted() {
        let buf =
            ManifestBuf::from_bytes(encode("svc", "soliton-svc", &["svc.ep"], &[])).expect("valid");
        let manifest = buf.decode();
        let backend = HostBackend::new();
        let mut env = DeterministicEnv::new(7, "test");
        let mut place = Place::new(buf.identity(), &manifest);
        let mut ticket = Endpoint::new(buf.identity());

        // Empty place: connect pends (Ok(None)) — the deadline is the
        // caller's policy.
        assert!(
            place
                .connect(&backend, &mut ticket)
                .expect("pend")
                .is_none()
        );

        let mut component =
            Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
                .expect("spawn");
        let published = component
            .publish_endpoint(&mut place, &backend, 0)
            .expect("publish provides[0]");

        // First connect with a never-connected ticket succeeds and stamps the
        // observed epoch.
        let channel = place
            .connect(&backend, &mut ticket)
            .expect("first connect")
            .expect("occupant live");
        assert_eq!(ticket.observed_epoch(), Some(FIRST_EPOCH));
        assert_eq!(channel.obj_type(), ObjType::CHANNEL);

        // The occupant retires cleanly; the place survives, empty.
        component.declare_quiescence().expect("quiesce");
        component.retire(&mut place, &backend).expect("retire");
        assert_eq!(place.state(), PlaceState::Empty);
        assert!(
            place
                .connect(&backend, &mut ticket)
                .expect("pend")
                .is_none()
        );

        // A restart spawn occupies under a higher epoch, same place identity.
        let mut component2 =
            Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
                .expect("restart spawn");
        assert_eq!(place.epoch(), FIRST_EPOCH + 1);
        component2
            .publish_endpoint(&mut place, &backend, 0)
            .expect("publish provides[0] again");

        // The client's stale ticket (epoch 1) refuses with PEER_RESTARTED and
        // is refreshed to the new epoch, so the retry succeeds: mapped to
        // ADR-026 `PEER_RESTARTED` (kernel/abi/errors.toml).
        let mut stale = Endpoint::with_observed_epoch(published.place, FIRST_EPOCH);
        let err = place
            .connect(&backend, &mut stale)
            .expect_err("stale epoch");
        assert_eq!(err, PEER_RESTARTED.with_detail(FIRST_EPOCH + 1));
        assert_eq!(stale.observed_epoch(), Some(FIRST_EPOCH + 1));
        assert!(
            place
                .connect(&backend, &mut stale)
                .expect("refreshed retry")
                .is_some()
        );

        // Endpoint names come from the manifest's provides table.
        assert_eq!(component2.endpoint_name(0), Some("svc.ep"));
        assert_eq!(component2.endpoint_name(1), None);

        // Out-of-range publish ordinal names the ordinal as written.
        let err = component2
            .publish_endpoint(&mut place, &backend, 5)
            .expect_err("no such declared endpoint");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(5));
        // Double publish of the same ordinal is refused the same way.
        let err = component2
            .publish_endpoint(&mut place, &backend, 0)
            .expect_err("already published");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(0));
    }

    #[test]
    fn retire_requires_quiescence_and_budget_exhaustion_retires_the_place() {
        let buf =
            ManifestBuf::from_bytes(encode("svc", "soliton-svc", &["svc.ep"], &[])).expect("valid");
        let manifest = buf.decode();
        let backend = HostBackend::new();
        let identity = buf.identity();
        let mut place = Place::new(identity, &manifest);
        let mut ticket = Endpoint::new(identity);
        let mut env = DeterministicEnv::new(7, "test");

        // Retiring before quiescence is a protocol-order violation; the place
        // stays occupied by the living occupant.
        let mut component =
            Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
                .expect("spawn");
        assert_eq!(
            component.retire(&mut place, &backend),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
        assert_eq!(place.state(), PlaceState::Occupied);

        component.declare_quiescence().expect("quiesce");
        component.retire(&mut place, &backend).expect("retire");

        // max_restarts = 2: two restart spawns fit in the window, the third
        // exhausts the budget and retires the place.
        occupy_retire_clean(&mut place, &backend, manifest, &mut env, Vec::new());
        occupy_retire_clean(&mut place, &backend, manifest, &mut env, Vec::new());
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
            .expect_err("budget exhausted");
        assert_eq!(err, ADMISSION_BUDGET_REFUSED.with_detail(2));
        assert!(place.is_retired());

        // Retired place: connects refuse PEER_CLOSED with the last epoch.
        let err = place.connect(&backend, &mut ticket).expect_err("retired");
        assert_eq!(err, PEER_CLOSED.with_detail(place.epoch()));
        // And no further spawn can resurrect it.
        let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
            .expect_err("retired place refuses spawn");
        assert_eq!(err, PEER_CLOSED.with_detail(place.epoch()));
    }

    #[test]
    fn zero_window_budget_declares_no_restart_ceiling() {
        let mut payload = Vec::new();
        fn put(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        put(&mut payload, "svc");
        put(&mut payload, "soliton-svc");
        payload.extend_from_slice(&1u16.to_le_bytes());
        put(&mut payload, "svc.ep");
        payload.extend_from_slice(&0u16.to_le_bytes()); // needs
        payload.extend_from_slice(&0u16.to_le_bytes()); // bind
        put(&mut payload, "soliton.test.v1");
        let mut header = sol_abi::CompiledManifestHeader {
            magic: MANIFEST_MAGIC,
            version: MANIFEST_VERSION,
            isolation: IsolationProfile::Isolated.as_u8(),
            restart_policy: RestartPolicy::Always.as_u8(),
            max_restarts: 1,
            budget_window_ms: 0,
            backoff_ms: 0,
            _pad: [0; 4],
            memory_bytes: 1_048_576,
            threads: 1,
            payload_len: payload.len() as u32,
            identity_hash: [0; 32],
        };
        header.identity_hash = sol_abi::manifest_identity_hash(&header, &payload);
        let bytes = {
            let mut out = Vec::with_capacity(sol_abi::HEADER_SIZE + payload.len());
            out.extend_from_slice(&header.to_le_bytes());
            out.extend_from_slice(&payload);
            out
        };
        let buf = ManifestBuf::from_bytes(bytes).expect("valid");
        let manifest = buf.decode();

        let mut place = Place::new(buf.identity(), &manifest);
        let mut env = DeterministicEnv::new(7, "test");
        // With no window declared, restarts never exhaust the budget.
        for _ in 0..5 {
            place.check_restart(&mut env).expect("no window, no cap");
        }
        assert_eq!(
            place.epoch(),
            0,
            "check_restart alone never bumps the epoch"
        );
    }

    #[test]
    fn place_refuses_a_foreign_ticket() {
        let buf = ManifestBuf::from_bytes(encode("svc", "soliton-svc", &[], &[])).expect("valid");
        let manifest = buf.decode();
        let backend = HostBackend::new();
        let mut env = DeterministicEnv::new(7, "test");
        let mut place = Place::new(buf.identity(), &manifest);
        let _component = Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
            .expect("spawn");

        let mut foreign = Endpoint::new([0xAB; 32]);
        let err = place
            .connect(&backend, &mut foreign)
            .expect_err("wrong place");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(0));
    }

    #[test]
    fn publish_after_quiescence_refuses_and_state_binds_to_the_manifest_schema() {
        let buf =
            ManifestBuf::from_bytes(encode("svc", "soliton-svc", &["svc.ep"], &[])).expect("valid");
        let manifest = buf.decode();
        let backend = HostBackend::new();
        let mut env = DeterministicEnv::new(7, "test");
        let mut place = Place::new(buf.identity(), &manifest);
        let mut component =
            Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
                .expect("spawn");

        // State must bind the manifest's declared schema id.
        let wrong_schema = crate::state::StateSchema::new("soliton.other.v1")
            .expect("valid id")
            .field("n", crate::state::FieldType::U64)
            .expect("field");
        let wrong_tree = crate::state::StateTree::build(wrong_schema).expect("tree");
        assert_eq!(
            component.publish_state(wrong_tree),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );

        component.declare_quiescence().expect("quiesce");
        component.declare_quiescence().expect("idempotent");
        assert!(component.is_quiescent());

        // After quiescence: publishes refused with PEER_CLOSED.
        assert_eq!(
            component.publish_endpoint(&mut place, &backend, 0),
            Err(PEER_CLOSED.with_detail(FIRST_EPOCH))
        );
        let schema = crate::state::StateSchema::new("soliton.test.v1")
            .expect("valid id")
            .field("n", crate::state::FieldType::U64)
            .expect("field");
        assert_eq!(
            component.publish_state(crate::state::StateTree::build(schema).expect("tree")),
            Err(PEER_CLOSED.with_detail(FIRST_EPOCH))
        );
    }
}
