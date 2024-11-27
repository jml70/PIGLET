function [Dx, Dy, Dz, I] = grad_operator_M1Q4(x1, x2, x3, xi)
    % grad_operator(x1, x2, x3, x1i, x2i, x3i)
    % 
    % construct the linear operators Dx, Dy, Dz such that
    %  gradx = Dx1 * psi(:)
    %  grady = Dx2 * psi(:)
    %  gradz = Dx3 * psi(:)
    % represent the x1, x2 and x3 derivatives of psi(x1,x2,x3) evaluated at
    % each of xi(:,k)
    %
    % Reference:
    %   https://turbulence.pha.jhu.edu/docs/Database-functions.pdf
    %
    arguments
        x1      (1,:) {issorted(x1,'strictmonotonic')}
        x2      (1,:) {issorted(x2,'strictmonotonic')}
        x3      (1,:) {issorted(x3,'strictmonotonic')}
        xi      (3,:)
    end
    dx1     = mean(diff(x1));
    dx2     = mean(diff(x2));
    dx3     = mean(diff(x3));
    n_grid  = [length(x1) length(x2) length(x3)];
    n_interp= size(xi, 2);
    assert(all(xi(1,:) > x1(1) & xi(1,:) < x1(end)), 'extrapolation not supported')
    assert(all(xi(2,:) > x2(1) & xi(2,:) < x2(end)), 'extrapolation not supported')
    assert(all(xi(3,:) > x3(1) & xi(3,:) < x3(end)), 'extrapolation not supported')

    %% find index
    % normalise coordinate
    z1  = (xi(1,:) - x1(1))/dx1;
    z2  = (xi(2,:) - x2(1))/dx2;
    z3  = (xi(3,:) - x3(1))/dx3;
    n   = ceil(z1);
    p   = ceil(z2);
    q   = ceil(z3);
    z1  = z1 - n + 1;
    z2  = z2 - p + 1;
    z3  = z3 - q + 1;
    assert(all(n >= 1 & n < n_grid(1)), 'extrapolation out of bounds not permitted')
    assert(all(p >= 1 & p < n_grid(2)), 'extrapolation out of bounds not permitted')
    assert(all(q >= 1 & q < n_grid(3)), 'extrapolation out of bounds not permitted')

    %% find nearby indices
    nn      = reshape(n + (-1:2)', [4 1 1 n_interp]);
    pp      = reshape(p + (-1:2)', [1 4 1 n_interp]);
    qq      = reshape(q + (-1:2)', [1 1 4 n_interp]);
    % boundary condition: repeat elements at end
    nn      = max(1, min(nn, n_grid(1)));
    pp      = max(1, min(pp, n_grid(2)));
    qq      = max(1, min(qq, n_grid(3)));
    idx     = nn + (pp-1)*n_grid(1) + (qq-1)*n_grid(1)*n_grid(2);
  
    %% find coefficients
    b1      = reshape(beta(z1), [4 1 1 n_interp]);
    b2      = reshape(beta(z2), [1 4 1 n_interp]);
    b3      = reshape(beta(z3), [1 1 4 n_interp]);
    g1      = reshape(grad(z1), [4 1 1 n_interp]) / dx1;
    g2      = reshape(grad(z2), [1 4 1 n_interp]) / dx2;
    g3      = reshape(grad(z3), [1 1 4 n_interp]) / dx3;

    % equations (17) and (49)
    Dx_coefs= g1 .* b2 .* b3;
    Dy_coefs= b1 .* g2 .* b3;
    Dz_coefs= b1 .* b2 .* g3;
    I_coefs = b1 .* b2 .* b3;

    %% construct operator 
    row     = repmat(reshape(1:n_interp,1,1,1,[]), 4, 4, 4);
    Dx      = sparse(row(:), idx(:), Dx_coefs(:), n_interp, prod(n_grid));
    Dy      = sparse(row(:), idx(:), Dy_coefs(:), n_interp, prod(n_grid));
    Dz      = sparse(row(:), idx(:), Dz_coefs(:), n_interp, prod(n_grid));
    I       = sparse(row(:), idx(:),  I_coefs(:), n_interp, prod(n_grid));
end

function b = beta(zeta)
    % equations 18-21 from
    % https://turbulence.pha.jhu.edu/docs/Database-functions.pdf
    b = [ zeta.*(zeta.*(1-zeta/2) - 1/2);
          zeta.^2.*(3/2*zeta-5/2) + 1;
          zeta.*(zeta.*(-3/2*zeta+2) + 1/2);
          zeta.^2.*(zeta/2-1/2)];                
end

function g = grad(zeta)
    % equations 50-53
    % from https://turbulence.pha.jhu.edu/docs/Database-functions.pdf
    g = [zeta.*(-3/2*zeta + 2) - 1/2;
         zeta.*(9/2*zeta-5);
         zeta.*(-9/2*zeta+4) + 1/2;
         zeta.*(3/2*zeta-1)];
end