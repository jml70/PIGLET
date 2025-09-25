function [D, BC] = laplace_operator_o2(n_grid, dx)
    % [D, BC] = laplace_operator_o2(p0, dx)
    %
	% define a scalar laplacian operator D for the 3D scalar field 
    % p (Nx x Ny x Nz) based on second order central finite differences
    % with Dirichlet boundary condition at edges. the boundary condition is
    % specified in p0
	%
	% Input parameters:
    %   p0      (Nx,Ny,Nz)  initial condition / boundary condition
    %   dx      1 x 3       spacing between grid elements
	%
	% Outputs:
	%	D		N_int x N	laplace operator applied to interior points
    %   BC      N_bc  x N   boundary condition applied to exterior points
	%	
    %   N       = Nx * Ny * Nz          = number of grid elements
    %   N_int   = (Nx-2)*(Ny-2)*(Nz-2)  = number of interior grid elements
    %   N_bc    = N - N_int             = number of boundary elements
    %
	%  for the Nx x Ny x Nz scalar field phi
	%		lap = D * phi(:)
    %           = flatten(del2(phi(2:end-1,2:end-1,2:end-1), dx(2), dx(1), dx(3)))
    arguments
        n_grid  (1,3)
        dx      (1,3)
    end

	%% number of elements
    assert(all(n_grid>=2), 'grid must have at least two elements in each dimension')
    N               = prod(n_grid);
    N_int           = prod(n_grid-2);

    %% boundary condition operator
    isouter             = false(n_grid);
    isouter([1 end],:,:)= true;
    isouter(:,[1 end],:)= true;
    isouter(:,:,[1 end])= true;
    idx                 = find(isouter(:))';
    N_bc                = length(idx);
    BC                  = sparse(1:N_bc, idx, ones(1,N_bc), N_bc, N);

	%% d/dx^2 operator on interior
    [imat,jmat,kmat]    = ndgrid(2:n_grid(1)-1, 2:n_grid(2)-1, 2:n_grid(3)-1);
    xint                = sub2ind(n_grid-2, imat-1, jmat-1, kmat-1);
    x0                  = sub2ind(n_grid, imat  , jmat  , kmat  );
	xp				    = sub2ind(n_grid, imat+1, jmat  , kmat  );
	xm				    = sub2ind(n_grid, imat-1, jmat  , kmat  );
    I                   = ones(numel(x0),1);
	Lxx			        = sparse([xint(:); xint(:); xint(:)], [xp(:); x0(:); xm(:)], [I; -2*I; I]/dx(1)^2, N_int, N);

	%% d/dy^2 operator on interior
    [imat,jmat,kmat]    = ndgrid(2:n_grid(1)-1, 2:n_grid(2)-1, 2:n_grid(3)-1);
    x0                  = sub2ind(n_grid, imat  , jmat  , kmat  );
	xp				    = sub2ind(n_grid, imat  , jmat+1, kmat  );
	xm				    = sub2ind(n_grid, imat  , jmat-1, kmat  );
    I                   = ones(numel(x0),1);
    Lyy			        = sparse([xint(:); xint(:); xint(:)], [xp(:); x0(:); xm(:)], [I; -2*I; I]/dx(2)^2, N_int, N);
    
	%% d/dz^2 operator
    [imat,jmat,kmat]    = ndgrid(2:n_grid(1)-1, 2:n_grid(2)-1, 2:n_grid(3)-1);
    x0                  = sub2ind(n_grid, imat  , jmat  , kmat  );
	xp				    = sub2ind(n_grid, imat  , jmat  , kmat+1);
	xm				    = sub2ind(n_grid, imat  , jmat  , kmat-1);
    I                   = ones(numel(x0),1);
    Lzz			        = sparse([xint(:); xint(:); xint(:)], [xp(:); x0(:); xm(:)], [I; -2*I; I]/dx(3)^2, N_int, N);
    
	%% evaluate contribution to Laplacian
	D				    = Lxx + Lyy + Lzz;
end
