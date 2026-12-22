# Tractor and semitrailer kinematics

The state is the tractor rear axle centre $P=(x,y)$, tractor heading $h$ and trailer heading $b$. Angles run anticlockwise from east. Define $u(a)=(\cos a,\sin a)$ and $n(a)=(-\sin a,\cos a)$. Let $L$ be the tractor wheelbase, $D$ the signed fifth-wheel lead measured forward from the rear axle, and $B$ the pin-to-axle distance. Steering $\delta$ is positive left. Reverse is excluded.

## Derivation

The tractor rolls without lateral slip, so $\dot P=v u(h)$ and $\omega=\dot h=v\tan\delta/L$. The kingpin is $K=P+D u(h)$ and the trailer axle is $A=K-B u(b)$. Differentiate the axle position and impose zero normal speed at that axle.

$$
0=n(b)^T\dot A = v\sin(h-b)+D\omega\cos(h-b)-B\dot b.
$$

Thus $\dot b=[v\sin(h-b)+D\omega\cos(h-b)]/B$. This agrees with the off-axle relation in [Ljungqvist, Axehill and Helmersson](https://arxiv.org/abs/1605.04393) after changing a rearward hitch offset to negative lead. The forward solver uses midpoint integration. Recorded poses use a separate midpoint projection of successive hitch displacements because steering inputs are unobserved.

## Independent checks

At steady radius $R$ the pin travels on a circle of radius $\sqrt{R^2+D^2}$. The trailer axle tangent is perpendicular to its radius, giving $R_A=\sqrt{R^2+D^2-B^2}$. Straight motion gives $\dot{(h-b)}=-v\sin(h-b)/B$, hence the aligned state attracts nearby forward motion. Automated checks integrate a turn at a 10.105 m rear axle radius and compare the converged radius within 1 mm. The inner polygon distance and outer corners must remain between 5.3 and 12.5 m, following [Directive 96/53/EC, Annex I, point 1.5](https://eur-lex.europa.eu/legal-content/EN/ALL/?uri=CELEX%3A01996L0053-20190814). This steady-state check does not assess transient swing, body clearance between units, mirrors or conformity.

## Design assumptions

The [tractor sheet](https://www.ymp-mobility.com/wp-content/uploads/2024/01/specs-tgs-4x2-22-440-bb-sa-ymp-mobility.pdf#page=16) gives total length, front and rear overhangs, and nominal front axle to kingpin distance. Subtracting gives a 3.600 m wheelbase and 0.575 m forward lead. The [platform trailer drawing](https://www.cargobull.com/ma/-/media/project/scb-sites/scb-global-site/media-center-en/brief-information-spr-bau-platform-semi-trailers.pdf#page=2) supplies a 7.7 m axle-group wheelbase. The study combines these references with a 13.6 m design envelope and an assumed common width of 2.50 m. Nose to pin is 4.630 m and pin to rear is 11.870 m. These assumptions do not describe a measured individual vehicle. Steering and rate limits are controller settings.

The pure-pursuit controller advances along sampled lane points with speed-dependent lookahead. SUMO route projection can change actual positions. External steering is enabled in the mixed experiment. The baseline calibration and training preserve SUMO motion, reconstructing a trailer for the learning environment. Logged lateral offset and sweep agreement are proxies. No individual trailer yaw was observed.
