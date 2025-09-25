function [jind, beta2, kind, beta3] = psplinebasis(obj, r2i, r3i)
    % evaluate coefficients for periodic 3rd order splines 
    % of a function f(r2,r3) 
    % r2 is defined on a periodic domain [0,domain(2)]
    % r3 is defined on a periodic domain [0,domain(3)]
    %
    % see equations 17-21 from:
    % https://turbulence.pha.jhu.edu/docs/Database-functions.pdf
    % Input:
    %   r2i     (1,P)   coordinates in r2 direction
    %   r3i     (1,P)   coordinates in r3 direction
    % Output:
    %   jind    (4,P)   indices of 4 non-zero spline coefficients in r2 direction
    %   beta2   (4,P)   values of 4 non-zero spline coefficients in r2 direction
    %   kind    (4,P)   indices of 4 non-zero spline coefficients in r3 direction
    %   beta3   (4,P)   values of 4 non-zero spline coefficients in r3 direction
    arguments
        obj     (1,1) ChannelGP
        r2i     (1,:)
        r3i     (1,:)
    end

    dx2 = obj.domain(2) / obj.n_k2;
    dx3 = obj.domain(3) / obj.n_k3;
    P   = length(r2i);
    assert(length(r3i) == P, 'size of r2i and r3i must match')
    assert(obj.splineorder==3, 'periodic spline accuracy in r2,r3 does not match accuracy in x1')

    %% map to periodic domain
    r2i     = mod(r2i, obj.domain(2));
    r3i     = mod(r3i, obj.domain(3));

    %% get coordinates on uniform grid
    % grid points are ordered
    %                       
    %   dx*(j0-1) dx*(j0) X dx*(j0+1) dx*(j0+2)
    r2hat   = r2i / dx2;
    r3hat   = r3i / dx3;
    j0      = floor(r2hat);% index of grid point to left of r2i
    k0      = floor(r3hat);% index of grid point to left of r3i
    zeta2   = r2hat - j0;
    zeta3   = r3hat - k0;

    %% find spline coefficients
    % spline coefficients
    beta2   = beta(zeta2);
    beta3   = beta(zeta3);
    % evaluate indices, making sure to wrap around at edges of domain
    jind    = mod(j0 + (-1:2)', obj.n_k2)+1;
    kind    = mod(k0 + (-1:2)', obj.n_k3)+1;

    %% construct sparse array
    %{
    pind    = repmat((1:P)', [1 4]);
    B0_r2   = sparse(pind, jind, beta2, P, obj.n_k2);
    B0_r3   = sparse(pind, kind, beta3, P, obj.n_k3);
    %}

    %% take transpose: output is P x 4
    beta2   = beta2.';
    beta3   = beta3.';
    jind    = jind.';
    kind    = kind.';
end

function B = beta(zeta)
    % equations (18)-(21)
    B = [zeta.*(zeta.*(-zeta/2+1) - 1/2);
         zeta.^2.*(3*zeta/2-5/2)+1;
         zeta.*(zeta.*(-3*zeta/2+2) + 1/2);
         zeta.^2.*(zeta/2-1/2)];
 end