function makeGrid(obj, x1vec, x2vec, x3vec)
    % makeGrid   Define grid in physical and wavenumber space
    % grid must be uniform and monotonic increasing
    %
    % Input:
    %   x1vec       (1,n1)   vector of x coordinates of grid points
    %   x2vec       (1,n2)   vector of y coordinates of grid points
    %   x3vec       (1,n3)   vector of z coordinates of grid points
    arguments
        obj         (1,1)   HomogeneousGP
        x1vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x1vec,'strictascend')}
        x2vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x2vec,'strictascend')}
        x3vec       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x3vec,'strictascend')}
    end

    %% set grid in physical space
    % must be spatially uniform and monotonic increasing
    tol             = 1e-9;
    dx1             = mean(diff(x1vec));
    dx2             = mean(diff(x2vec));
    dx3             = mean(diff(x3vec));
    assert(all(abs(diff(x1vec) - mean(diff(x1vec))) < tol), 'x1vec must be uniformly spaced');
    assert(all(abs(diff(x2vec) - mean(diff(x2vec))) < tol), 'x2vec must be uniformly spaced');
    assert(all(abs(diff(x3vec) - mean(diff(x3vec))) < tol), 'x3vec must be uniformly spaced');
    obj.x1vec        = x1vec;
    obj.x2vec        = x2vec;
    obj.x3vec        = x3vec;
    obj.n_x          = [length(x1vec), length(x2vec), length(x3vec)];

    % set domain size
    obj.domainSize   = [dx1 dx2 dx3].*obj.n_x;
    obj.domain       = [min(x1vec), min(x2vec), min(x3vec)] + [0;1]*obj.domainSize;

    %% set grid in wavenumber space
    obj.k1vec        = [0 : floor(obj.n_x(1)/2), -floor((obj.n_x(1)-1)/2):-1] * (2*pi/obj.domainSize(1));
    obj.k2vec        = [0 : floor(obj.n_x(2)/2), -floor((obj.n_x(2)-1)/2):-1] * (2*pi/obj.domainSize(2));
    obj.k3vec        = [0 : floor(obj.n_x(3)/2), -floor((obj.n_x(3)-1)/2):-1] * (2*pi/obj.domainSize(3));
end