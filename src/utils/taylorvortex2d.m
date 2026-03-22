function [U, p, gradp, nudel2U] = taylorvortex2d(xy, A0, kappa, nu, t)
    % [U, p, gradp, nudel2U] = taylorvortex2d(xy, A0, kappa, nu, t)
    % computes the 2D Taylor vortex solution of the incompressible
    % Navier-Stokes equations at time t
    %
    % The general solution (for arbitrary wavenumbers kappa(1), kappa(2)) is
    %
    % u(x,y,t) = +A*kappa(2)*cos(kappa(1)*x)*sin(kappa(2)*y)*exp(-k*t)
    % v(x,y,t) = -A*kappa(1)*sin(kappa(1)*x)*cos(kappa(2)*y)*exp(-k*t)
    % p(x,y,t) = -A^2/4*(kappa(2)^2*cos(2*kappa(1)*x) + kappa(1)^2*cos(2*kappa(2)*y))
    % where k = nu*(kappa(1)^2 + kappa(2)^2)
    %
    % Input:
    %  xy      (2,:) coordinates to evaluate field quantities at
    %  A0      (1,1) scalar amplitude of velocity field at time t=0
    %  kappa   (2,1) wavenumbers in x and y directions
    %  nu      (1,1) kinematic viscosity
    %  t       (1,1) time to evaluate solution at
    % Output:
    %  U       (2,:) velocity field at xy
    %  p       (1,:) pressure field at xy
    %  gradp   (2,:) pressure gradient at xy
    %  nudel2U (2,:) viscous term nu*del^2(U) at xy

    arguments
        xy      (2,:)   double {mustBeReal}
        A0      (1,1)   double {mustBeReal}
        kappa   (2,1)   double {mustBeReal}
        nu      (1,1)   double {mustBeReal}
        t       (1,1)   double {mustBeReal} = 0
    end

    %% exponential decay factor
    k = nu * (kappa(1)^2 + kappa(2)^2);
    E = exp(-k*t);
    E2= E.^2;

    %% velocity field
    U = [ A0 * kappa(2) * cos(kappa(1)*xy(1,:)) .* sin(kappa(2)*xy(2,:)) .* E;
         -A0 * kappa(1) * sin(kappa(1)*xy(1,:)) .* cos(kappa(2)*xy(2,:)) .* E ];

    %% pressure field
    p = -A0^2/4 * ( kappa(2)^2*cos(2*kappa(1)*xy(1,:)) + kappa(1)^2*cos(2*kappa(2)*xy(2,:)) ) .* E2;

    %% pressure gradient
    prefactor = A0^2/2 * kappa(1)*kappa(2) * E2;
    gradp = [kappa(2) * sin(2*kappa(1)*xy(1,:));
             kappa(1) * sin(2*kappa(2)*xy(2,:)) ] .* prefactor;
    
    %% viscous term
    nudel2U = -(kappa(1)^2 + kappa(2)^2) * U * nu;