function [L,Lxx,Lyy,Lzz] = del_operator_o2(n_grid, dx)
	% D = del_operator_o2(n_grid, dx)
	% 
	% define a scalar laplacian operator D for the 3D scalar field 
    % phi (Nx x Ny x Nz) based on second order central finite differences
    % with Dirichlet boundary condition phi = 0 at edges
	%
	% Input parameters:
    %   n_grid  1 x 3       number of grid elements
    %   dx      1 x 3       spacing between grid elements
	%
	% Outputs:
	%	L		N x N		laplacian operator
	%	
	%  for the Nx x Ny x Nz scalar field phi
	%		lap = D * phi(:)
    %           = flatten(del2(phi, dx(2), dx(1), dx(3)))
    arguments
        n_grid      (1,3)   {mustBePositive,mustBeInteger}
        dx          (1,3) = [1 1 1]
    end

	%% number of elements
    assert(all(n_grid>=2), 'grid must have at least two elements in each dimension')
    N               = prod(n_grid);

	%% d/dx^2 operator
    [imat,jmat,kmat]= ndgrid(2:n_grid(1)-1, 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat  , kmat  );
	xp				= sub2ind(n_grid, imat+1, jmat  , kmat  );
	xm				= sub2ind(n_grid, imat-1, jmat  , kmat  );
    I               = ones(numel(x0),1);
	Lxx			    = sparse([x0(:); x0(:); x0(:)], [xp(:); x0(:); xm(:)], [I; -2*I; I]/dx(1)^2, N, N);
    % at left boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(1, 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat, kmat);
    xp              = sub2ind(n_grid, imat+1, jmat, kmat);
    I               = ones(numel(x0),1);
    Lxx             = Lxx + sparse([x0(:); x0(:)], [x0(:); xp(:)], [-2*I; I]/dx(1)^2, N, N);
    % at right boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(n_grid(1), 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat, kmat);
    xm              = sub2ind(n_grid, imat-1, jmat, kmat);
    I               = ones(numel(x0),1);
    Lxx             = Lxx + sparse([x0(:); x0(:)], [x0(:); xm(:)], [-2*I; I]/dx(1)^2, N, N);

    %{
    % linearly extrapolate from interior
    [jmat,kmat]     = ndgrid(1:n_grid(2), 1:n_grid(3));
    I               = ones(size(jmat));
    x1              = sub2ind(n_grid, 1*I, jmat, kmat);
    x2              = sub2ind(n_grid, 2*I, jmat, kmat);
    x3              = sub2ind(n_grid, 3*I, jmat, kmat);
    Lxx(x1,:)       = 2*Lxx(x2,:) - Lxx(x3,:);
    xm0             = sub2ind(n_grid, (n_grid(1)  )*I, jmat, kmat);
    xm1             = sub2ind(n_grid, (n_grid(1)-1)*I, jmat, kmat);
    xm2             = sub2ind(n_grid, (n_grid(1)-2)*I, jmat, kmat);
    Lxx(xm0,:)      = 2*Lxx(xm1,:)- Lxx(xm2,:);
    clear x0 xp xm
    %}

	%% d/dy^2 operator
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 2:n_grid(2)-1, 1:n_grid(3));
    y0              = sub2ind(n_grid, imat  , jmat  , kmat  );
	yp				= sub2ind(n_grid, imat  , jmat+1, kmat  );
	ym				= sub2ind(n_grid, imat  , jmat-1, kmat  );
    I               = ones(numel(imat),1);
    Lyy			    = sparse([y0(:); y0(:); y0(:)], [yp(:); y0(:); ym(:)], [I; -2*I; I]/dx(2)^2, N, N);
    % at left boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(1:n_grid(2), 1, 1:n_grid(3));
    y0              = sub2ind(n_grid, imat, jmat  , kmat);
    yp              = sub2ind(n_grid, imat, jmat+1, kmat);
    I               = ones(numel(y0),1);
    Lyy             = Lyy + sparse([y0(:); y0(:)], [y0(:); yp(:)], [-2*I; I]/dx(2)^2, N, N);
    % at right boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(1:n_grid(2), n_grid(2), 1:n_grid(3));
    y0              = sub2ind(n_grid, imat, jmat  , kmat);
    ym              = sub2ind(n_grid, imat, jmat-1, kmat);
    I               = ones(numel(x0),1);
    Lyy             = Lyy + sparse([y0(:); y0(:)], [y0(:); ym(:)], [-2*I; I]/dx(2)^2, N, N);

    %{
    clear y0 yp ym
    % linearly extrapolate from interior
    [imat,kmat]     = ndgrid(1:n_grid(1), 1:n_grid(3));
    I               = ones(size(imat));
    y1              = sub2ind(n_grid, imat, 1*I, kmat);
    y2              = sub2ind(n_grid, imat, 2*I, kmat);
    y3              = sub2ind(n_grid, imat, 3*I, kmat);
    Lyy(y1,:)       = 2*Lyy(y2,:) - Lyy(y3,:);
    ym0             = sub2ind(n_grid, imat, (n_grid(2)  )*I, kmat);
    ym1             = sub2ind(n_grid, imat, (n_grid(2)-1)*I, kmat);
    ym2             = sub2ind(n_grid, imat, (n_grid(2)-2)*I, kmat);
    Lyy(ym0,:)      = 2*Lyy(ym1,:)- Lyy(ym2,:);
    %}

	%% d/dz^2 operator
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), 2:n_grid(3)-1);
    z0              = sub2ind(n_grid, imat  , jmat  , kmat  );
	zp				= sub2ind(n_grid, imat  , jmat  , kmat+1);
	zm				= sub2ind(n_grid, imat  , jmat  , kmat-1);
    I               = ones(numel(imat),1);
    Lzz			    = sparse([z0(:); z0(:); z0(:)], [zp(:); z0(:); zm(:)], [I; -2*I; I]/dx(3)^2, N, N);
    clear z0 zp zm
    % at left boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), 1);
    z0              = sub2ind(n_grid, imat, jmat, kmat  );
    zp              = sub2ind(n_grid, imat, jmat, kmat+1);
    I               = ones(numel(z0),1);
    Lzz             = Lzz + sparse([z0(:); z0(:)], [z0(:); zp(:)], [-2*I; I]/dx(3)^2, N, N);
    % at right boundary, assume phi = 0
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), n_grid(3));
    z0              = sub2ind(n_grid, imat, jmat, kmat  );
    zm              = sub2ind(n_grid, imat, jmat, kmat-1);
    I               = ones(numel(z0),1);
    Lzz             = Lzz + sparse([z0(:); z0(:)], [z0(:); zm(:)], [-2*I; I]/dx(3)^2, N, N);

    %{
    % linearly extrapolate from interior
    [imat,jmat]     = ndgrid(1:n_grid(1), 1:n_grid(2));
    I               = ones(size(imat));
    z1              = sub2ind(n_grid, imat, jmat, 1*I);
    z2              = sub2ind(n_grid, imat, jmat, 2*I);
    z3              = sub2ind(n_grid, imat, jmat, 3*I);
    Lzz(z1,:)       = 2*Lzz(z2,:) - Lzz(z3,:);
    zm0             = sub2ind(n_grid, imat, jmat, (n_grid(3)  )*I);
    zm1             = sub2ind(n_grid, imat, jmat, (n_grid(3)-1)*I);
    zm2             = sub2ind(n_grid, imat, jmat, (n_grid(3)-2)*I);
    Lzz(zm0,:)      = 2*Lzz(zm1,:)- Lzz(zm2,:);
    %}
	
	%% evaluate contribution to Laplacian
	L				= Lxx + Lyy + Lzz;
end
